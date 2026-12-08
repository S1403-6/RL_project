"""
adversarial_trainer.py
======================
Shared adversarial-imitation pipeline used by AIRL (airl/airl_ppo_train.py) and GAIL
(gail/gail_ppo_train.py). Both use exactly this code; they only plug in a different
discriminator, so the comparison is fair.

Generator: Stable-Baselines3 PPO (MlpPolicy on the 32-D camera features), warm-started from
behavioural cloning (bc/train_imitation.py). The environment reward is NEVER used for training
(only logged); the only learning signal is the discriminator.

Per PPO rollout (n_envs x n_steps transitions), in a callback that runs before PPO's update:
  1. store the rollout's transitions (s, raw action, s', terminal) in a replay of recent policy data;
     every terminal transition goes to the absorbing state s_a and adds one s_a -> s_a self-loop
     (DAC, Kostrikov et al. 2019). Expert demonstrations are augmented the same way.
  2. train the discriminator (BCE expert=1 / policy=0, gradient penalty) for d_updates minibatches.
     AIRL uses log pi(a|s) of the *current* policy, on the raw Gaussian action.
  3. relabel the rollout rewards with the discriminator reward
        AIRL  r = f(s, a, s') - log pi(a|s)        GAIL  r = -log(1 - D(s, a))
     terminal transitions additionally get gamma * r_abs / (1 - gamma) (the learned value of the
     absorbing state, which removes the survival / early-termination bias without a hand-made goal
     bonus); time-limit truncations bootstrap from V(s').
     Rewards are divided by a running std, then SB3 recomputes GAE returns / advantages.
  4. for the first `critic_warmup` rollouts only the critic is trained (actor frozen), so a
     random critic cannot wreck the BC-initialised policy.

v2 stabilisers (shared by both methods, see IMPLEMENTATION.md section 6):
  * the policy std is kept in [min_std, max_std]. AIRL's reward -log pi is the only
    action-dependent part of f - log pi (f is state-only), so without a bound it keeps inflating
    the policy std (0.20 -> 0.39 over 500k steps in v1), and training success collapsed;
  * the policy and discriminator learning rates decay linearly to `lr_floor` x their start value;
  * the best checkpoint is chosen by a deterministic validation run (seeds 70000+, which are
    disjoint from the evaluation seeds 50000+ and the reward-analysis seeds 90000+), not by
    rolling training success.
"""
import csv
import os
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

import airl_env as E
from paths import BC_PATH, DEMO_PATH, ROOT  # noqa: F401

OBS_DIM, ACT_DIM = 32, 2

POLICY_KWARGS = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=nn.Tanh, log_std_init=-1.6)


# ----------------------------------------------------------------------------- helpers
class SpaceEnv(gym.Env):
    """Spaces-only stand-in env (used to build / load PPO models without PyBullet)."""

    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)

    def reset(self, seed=None, options=None):
        return np.zeros(OBS_DIM, np.float32), {}

    def step(self, action):
        return np.zeros(OBS_DIM, np.float32), 0.0, True, False, {}


def make_vec_env(n_envs, seed, scenario="mixed"):
    fns = [E.env_factory(seed * 1000 + i, scenario) for i in range(n_envs)]
    # fork: the PyBullet workers share the parent's memory instead of each importing torch
    return SubprocVecEnv(fns, start_method="fork") if n_envs > 1 else DummyVecEnv(fns)


def make_ppo(env, **kw):
    cfg = dict(n_steps=512, batch_size=256, n_epochs=5, learning_rate=1e-4, gamma=0.99, gae_lambda=0.95,
               clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.02,
               policy_kwargs=POLICY_KWARGS, device="cpu", verbose=0)
    cfg.update(kw)
    return PPO("MlpPolicy", env, **cfg)


def load_stats():
    d = np.load(E.OBS_STATS_PATH)
    return d["mean"].astype(np.float32), d["std"].astype(np.float32)


def augment(obs, absorbing_flag):
    obs = np.asarray(obs, np.float32)
    flag = np.full(obs.shape[:-1] + (1,), absorbing_flag, np.float32)
    return np.concatenate([obs, flag], -1)


ABSORBING = augment(np.zeros(OBS_DIM, np.float32), 1.0)


class ExpertData:
    """Normalized demonstrations as (s, a, s', loop) with DAC absorbing transitions."""

    def __init__(self, path=DEMO_PATH, device="cpu"):
        d = np.load(path)
        mean, std = load_stats()
        s = (d["observations"] - mean) / std
        s2 = (d["next_observations"] - mean) / std
        done = d["dones"] > 0.5
        S = augment(s, 0.0)
        S2 = np.where(done[:, None], ABSORBING[None], augment(s2, 0.0))
        A = d["actions_normalized"].astype(np.float32)
        n_abs = int(done.sum())
        self.S = torch.as_tensor(np.concatenate([S, np.repeat(ABSORBING[None], n_abs, 0)]), device=device)
        self.S2 = torch.as_tensor(np.concatenate([S2, np.repeat(ABSORBING[None], n_abs, 0)]), device=device)
        self.A = torch.as_tensor(np.concatenate([A, np.zeros((n_abs, ACT_DIM), np.float32)]), device=device)
        self.loop = torch.as_tensor(np.r_[np.zeros(len(S)), np.ones(n_abs)].astype(np.float32), device=device)
        self.n_transitions, self.n_episodes = len(S), n_abs
        self.raw_obs = d["observations"]

    def sample(self, n):
        i = torch.randint(len(self.S), (n,))
        return self.S[i], self.A[i], self.S2[i], self.loop[i]


class PolicyReplay:
    def __init__(self, capacity):
        self.cap, self.n, self.p = capacity, 0, 0
        self.S = torch.zeros(capacity, OBS_DIM + 1)
        self.S2 = torch.zeros(capacity, OBS_DIM + 1)
        self.A = torch.zeros(capacity, ACT_DIM)
        self.loop = torch.zeros(capacity)

    def add_batch(self, S, A, S2, loop):
        B = len(S)
        idx = (self.p + torch.arange(B)) % self.cap
        self.S[idx], self.A[idx], self.S2[idx], self.loop[idx] = S, A, S2, loop
        self.p = int((self.p + B) % self.cap)
        self.n = min(self.cap, self.n + B)

    def sample(self, n):
        i = torch.randint(self.n, (n,))
        return self.S[i], self.A[i], self.S2[i], self.loop[i]


class RunningVar:
    def __init__(self):
        self.m, self.v, self.n = 0.0, 1.0, 1e-4

    def update(self, x):
        x = np.asarray(x, np.float64).ravel()
        bm, bv, bn = x.mean(), x.var(), x.size
        d, tot = bm - self.m, self.n + bn
        self.m += d * bn / tot
        self.v = (self.v * self.n + bv * bn + d * d * self.n * bn / tot) / tot
        self.n = tot


def policy_log_prob(policy, S, A, loop):
    """log pi(a|s) under the current policy for raw actions; 0 for absorbing self-loops."""
    with torch.no_grad():
        lp = policy.get_distribution(S[:, :OBS_DIM]).log_prob(A)
    return torch.where(loop > 0.5, torch.zeros_like(lp), lp)


VAL_SEED0 = 70_000


def validate(model, env, n):
    """Deterministic validation episodes cycling over the training families -> (success, collision)."""
    succ = coll = 0.0
    for i in range(n):
        obs, _ = env.reset(seed=VAL_SEED0 + i, options={"scenario": E.TRAIN_SCENARIOS[i % len(E.TRAIN_SCENARIOS)]})
        while True:
            obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            if term or trunc:
                break
        succ += float(info["goal_reached"]) / n
        coll += float(info["collision"] or info["wall_hit"]) / n
    return succ, coll


def actor_parameters(policy):
    return list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters()) + [policy.log_std]


# ----------------------------------------------------------------------------- callback
class AdversarialCallback(BaseCallback):
    def __init__(self, disc, expert, cfg, log_path, model_prefix):
        super().__init__()
        self.disc, self.expert, self.cfg = disc, expert, cfg
        self.d_opt = torch.optim.Adam(disc.parameters(), lr=cfg["d_lr"], betas=(0.5, 0.999), weight_decay=1e-5)
        self.replay = PolicyReplay(cfg["replay"])
        self.rvar = RunningVar()
        self.model_prefix = model_prefix
        self.it = 0
        self.best = (-1.0, 0.0)
        self.val_env = None
        self.val = (float("nan"), float("nan"))
        self.episodes = []                    # (success, collision, wall, timeout, length)
        self.t0 = time.time()
        self.logf = open(log_path, "w", newline="")
        self.log = csv.writer(self.logf)
        self.log.writerow(["iteration", "timesteps", "success", "collision", "wall_hit", "timeout", "ep_len",
                           "D_expert", "D_policy", "d_loss", "reward_mean", "reward_absorbing", "std", "time_s",
                           "val_success", "val_collision"])

    def clamp_std(self):
        lo, hi = self.cfg["min_std"], self.cfg["max_std"]
        if hi > 0:
            with torch.no_grad():
                self.model.policy.log_std.clamp_(float(np.log(lo)), float(np.log(hi)))

    # -------------------------------------------------- per step
    def _on_rollout_start(self):
        self.clamp_std()                      # after PPO's previous update
        self.nxt, self.term, self.trunc = [], [], []

    def _on_step(self):
        new_obs, dones, infos = self.locals["new_obs"], self.locals["dones"], self.locals["infos"]
        nxt = np.array(new_obs, np.float32, copy=True)
        term = np.zeros(len(dones), np.float32)
        trunc = np.zeros(len(dones), np.float32)
        for i, d in enumerate(dones):
            if d:
                nxt[i] = infos[i]["terminal_observation"]
                tr = bool(infos[i].get("TimeLimit.truncated", False))
                trunc[i], term[i] = float(tr), float(not tr)
                self.episodes.append((float(infos[i]["goal_reached"]), float(infos[i]["collision"]),
                                      float(infos[i]["wall_hit"]), float(tr), float(infos[i]["t"])))
        self.nxt.append(nxt); self.term.append(term); self.trunc.append(trunc)
        return True

    # -------------------------------------------------- per rollout
    def _on_rollout_end(self):
        self.it += 1
        cfg, disc, policy = self.cfg, self.disc, self.model.policy
        buf = self.model.rollout_buffer
        T, N = buf.rewards.shape
        obs = torch.as_tensor(buf.observations.reshape(T * N, OBS_DIM))
        act = torch.as_tensor(buf.actions.reshape(T * N, ACT_DIM))            # raw (unclipped) actions
        logp = torch.as_tensor(buf.log_probs.reshape(T * N))                  # log pi of those raw actions
        nxt = torch.as_tensor(np.stack(self.nxt).reshape(T * N, OBS_DIM))
        term = torch.as_tensor(np.stack(self.term).reshape(T * N))
        trunc = np.stack(self.trunc).reshape(T * N) > 0.5
        absorbing = torch.as_tensor(ABSORBING)

        S = torch.cat([obs, torch.zeros(T * N, 1)], 1)
        S2 = torch.where(term[:, None] > 0.5, absorbing[None], torch.cat([nxt, torch.zeros(T * N, 1)], 1))
        n_abs = int(term.sum().item())
        self.replay.add_batch(S, act, S2, torch.zeros(T * N))
        if n_abs:
            self.replay.add_batch(absorbing.repeat(n_abs, 1), torch.zeros(n_abs, ACT_DIM), absorbing.repeat(n_abs, 1),
                                  torch.ones(n_abs))

        # ---- discriminator (learning rate decays with PPO's progress)
        frac = max(cfg["lr_floor"], self.model._current_progress_remaining) if cfg["lr_decay"] else 1.0
        for grp in self.d_opt.param_groups:
            grp["lr"] = cfg["d_lr"] * frac
        d_loss = d_e = d_p = 0.0
        for _ in range(cfg["d_updates"]):
            es, ea, es2, el = self.expert.sample(cfg["d_batch"])
            ps, pa, ps2, pl = self.replay.sample(cfg["d_batch"])
            lpe = policy_log_prob(policy, es, ea, el) if disc.uses_log_pi else None
            lpp = policy_log_prob(policy, ps, pa, pl) if disc.uses_log_pi else None
            le = disc.logits(es, ea, es2, lpe)
            lq = disc.logits(ps, pa, ps2, lpp)
            loss = F.binary_cross_entropy_with_logits(le, torch.ones_like(le)) + \
                F.binary_cross_entropy_with_logits(lq, torch.zeros_like(lq))
            if cfg["gp"] > 0:
                eps = torch.rand(len(es), 1)
                xs = (eps * es + (1 - eps) * ps).requires_grad_(True)
                xa = (eps * ea + (1 - eps) * pa).requires_grad_(True)
                xs2 = (eps * es2 + (1 - eps) * ps2).requires_grad_(True)
                score = disc.gp_score(xs, xa, xs2)
                grads = torch.autograd.grad(score.sum(), [xs, xa, xs2], create_graph=True, allow_unused=True)
                gn = torch.sqrt(sum((g ** 2).sum(1) for g in grads if g is not None) + 1e-8)
                loss = loss + cfg["gp"] * ((gn - 1.0) ** 2).mean()
            self.d_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
            self.d_opt.step()
            d_loss += loss.item() / cfg["d_updates"]
            d_e += torch.sigmoid(le).mean().item() / cfg["d_updates"]
            d_p += torch.sigmoid(lq).mean().item() / cfg["d_updates"]

        # ---- rewards for this rollout
        with torch.no_grad():
            r = disc.reward(S, act, S2, logp if disc.uses_log_pi else None)
            r_abs = disc.absorbing_reward(absorbing[None])[0].item()
            self.rvar.update(r.numpy())
            sigma = float(np.sqrt(self.rvar.v) + 1e-8)
            rn = r / sigma + term * (cfg["gamma"] * r_abs / (1.0 - cfg["gamma"])) / sigma
            if trunc.any():
                idx = torch.as_tensor(np.nonzero(trunc)[0])
                rn[idx] += cfg["gamma"] * policy.predict_values(nxt[idx]).squeeze(-1)
        buf.rewards[:] = rn.numpy().reshape(T, N)
        buf.compute_returns_and_advantage(last_values=self.locals["values"], dones=self.locals["dones"])

        # ---- critic warm-up: actor frozen during the first rollouts
        frozen = self.it <= cfg["critic_warmup"]
        for prm in actor_parameters(policy):
            prm.requires_grad_(not frozen)

        # ---- logging / checkpoints
        last = np.array(self.episodes[-100:]) if self.episodes else np.zeros((1, 5))
        succ, coll, wall, tmo, ep_len = last.mean(0)
        std = policy.log_std.exp().mean().item()
        ready = self.it > cfg["critic_warmup"] and len(self.episodes) >= 100
        val_now = cfg["val_every"] > 0 and ready and self.it % cfg["val_every"] == 0
        if val_now:
            # the policy used here is the one about to be updated; it is the policy that produced this rollout
            if self.val_env is None:
                self.val_env = E.AirlNavEnv(scenario="mixed")
            self.val = validate(self.model, self.val_env, cfg["val_episodes"])
        self.log.writerow([self.it, self.num_timesteps, f"{succ:.3f}", f"{coll:.3f}", f"{wall:.3f}", f"{tmo:.3f}",
                           f"{ep_len:.1f}", f"{d_e:.3f}", f"{d_p:.3f}", f"{d_loss:.4f}", f"{r.mean().item():.4f}",
                           f"{r_abs:.4f}", f"{std:.3f}", f"{time.time() - self.t0:.0f}",
                           f"{self.val[0]:.3f}" if val_now else "", f"{self.val[1]:.3f}" if val_now else ""])
        self.logf.flush()
        if self.it % 5 == 0 or self.it == 1:
            print(f"[{disc.kind}] it {self.it:4d} steps {self.num_timesteps:8d} | succ {succ:.2f} coll {coll:.2f} "
                  f"wall {wall:.2f} tmo {tmo:.2f} len {ep_len:5.1f} | D(exp) {d_e:.2f} D(pol) {d_p:.2f} "
                  f"r {r.mean().item():+.3f} r_abs {r_abs:+.3f} std {std:.3f} | {time.time() - self.t0:.0f}s", flush=True)
        if val_now:
            print(f"[{disc.kind}] validation ({cfg['val_episodes']} deterministic episodes): "
                  f"success {self.val[0]:.2f} collision {self.val[1]:.2f}", flush=True)
        # best checkpoint: validation success (ties -> fewer collisions); rolling train success if no validation
        if cfg["val_every"] > 0:
            key = (self.val[0], -self.val[1]) if val_now else None
        else:
            key = (succ, 0.0) if ready else None
        if key is not None and key >= self.best:
            self.best = key
            self.model.save(self.model_prefix + "_best")
            torch.save(disc.state_dict(), self.model_prefix + "_discriminator_best.pth")

    def _on_training_end(self):
        self.logf.close()
        if self.val_env is not None:
            self.val_env.close()


# ----------------------------------------------------------------------------- entry
def add_args(ap):
    ap.add_argument("--total-steps", type=int, default=500_000)
    ap.add_argument("--n-envs", type=int, default=2)
    ap.add_argument("--n-steps", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--d-lr", type=float, default=3e-4)
    ap.add_argument("--d-updates", type=int, default=10)
    ap.add_argument("--d-batch", type=int, default=256)
    ap.add_argument("--gp", type=float, default=10.0)
    ap.add_argument("--replay", type=int, default=16384)
    ap.add_argument("--critic-warmup", type=int, default=10)
    ap.add_argument("--init-log-std", type=float, default=-1.6)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--min-std", type=float, default=0.05)
    ap.add_argument("--max-std", type=float, default=0.25, help="upper bound on the policy std (0 = no bound)")
    ap.add_argument("--no-lr-decay", action="store_true", help="constant learning rates (v1 behaviour)")
    ap.add_argument("--lr-floor", type=float, default=0.1, help="final lr as a fraction of the initial lr")
    ap.add_argument("--val-every", type=int, default=15, help="validate every N rollouts (0 = best by train success)")
    ap.add_argument("--val-episodes", type=int, default=15)
    ap.add_argument("--bc", default=BC_PATH, help="BC warm start ('' = none)")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def train(disc_cls, model_prefix, args, metrics_path=None):
    """model_prefix: models go to <prefix>.zip / _best.zip / _discriminator(_best).pth;
    metrics_path: per-iteration training log (default <prefix>_metrics.csv)."""
    metrics_path = metrics_path or model_prefix + "_metrics.csv"
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    cfg = dict(d_lr=args.d_lr, d_updates=args.d_updates, d_batch=args.d_batch, gp=args.gp, replay=args.replay,
               critic_warmup=args.critic_warmup, gamma=args.gamma, min_std=args.min_std, max_std=args.max_std,
               lr_decay=not args.no_lr_decay, lr_floor=args.lr_floor, val_every=args.val_every,
               val_episodes=args.val_episodes)
    expert = ExpertData()
    venv = make_vec_env(args.n_envs, seed=args.seed + 1)
    lr0, floor = args.lr, args.lr_floor
    lr = lr0 if args.no_lr_decay else (lambda progress_remaining: lr0 * max(floor, progress_remaining))
    model = make_ppo(venv, n_steps=args.n_steps, learning_rate=lr, gamma=args.gamma, target_kl=args.target_kl,
                     seed=args.seed)
    if args.bc:
        bc = PPO.load(args.bc, device="cpu")
        model.policy.load_state_dict(bc.policy.state_dict())
        print("warm start from", args.bc, flush=True)
    model.policy.log_std.data.fill_(args.init_log_std)
    for prm in actor_parameters(model.policy):          # actor frozen during critic warm-up
        prm.requires_grad_(args.critic_warmup <= 0)
    disc = disc_cls(OBS_DIM, ACT_DIM, gamma=args.gamma)
    print(f"[{disc.kind}] expert transitions {expert.n_transitions} ({expert.n_episodes} episodes) | "
          f"{args.total_steps} steps, {args.n_envs} envs x {args.n_steps}", flush=True)
    cb = AdversarialCallback(disc, expert, cfg, metrics_path, model_prefix)
    model.learn(total_timesteps=args.total_steps, callback=cb)
    model.save(model_prefix)
    torch.save(disc.state_dict(), model_prefix + "_discriminator.pth")
    venv.close()
    print(f"done -> {model_prefix}.zip (best: {model_prefix}_best.zip, success {cb.best[0]:.2f})")
