"""Train one model:  python -m imitation.train --algo {bc,gail,airl} --seed N [--steps 3000000]

GAIL and AIRL share the policy network, PPO, expert data and settings. They differ only in the
discriminator and the reward it gives:
    GAIL  D(s, a) = sigmoid(f(s, a)),                    reward -log(1 - D)
    AIRL  f(s, s') = g(s) + gamma h(s') - h(s),          reward f - log pi(a|s)
--algo ppo is a diagnostic for the learner itself: the same PPO with a hand-written reward.
Reaching the goal and crashing lead to two different absorbing states (the expert only ever
reaches the goal one), so neither reward sign favours stalling or ending early. A timeout is
not an ending: the value of the next state is used. No hand-written reward is used.
"""
import argparse
import csv
import os
import random
import time
import numpy as np
import torch
from torch import nn
from imitation import expert
from imitation.obs import OBS_DIM, ACT_DIM
from imitation.workers import Workers

GAMMA, LAM, CLIP = 0.995, 0.95, 0.2
# when the policy starts from behaviour cloning (--init): protect it
INIT_LOG_STD, MAX_INIT_LOG_STD, CRITIC_ONLY = -1.9, -1.2, 10
BATCH, ROLLOUT, EPOCHS = 512, 20480, 10
RUNS = os.path.join(os.path.dirname(__file__), "runs")
GOAL_FLAG, CRASH_FLAG = OBS_DIM, OBS_DIM + 1        # extra inputs that mark the absorbing states
D_IN = OBS_DIM + 2


def mlp(n_in, n_out, hidden=128):
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                        nn.Linear(hidden, n_out))
    with torch.no_grad():
        net[-1].weight *= 0.1
        net[-1].bias *= 0.0
    return net


def weights_of(net):
    return [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
            for m in net if isinstance(m, nn.Linear)]


def save(path, actor, log_std):
    w = weights_of(actor)
    np.savez(path, log_std=log_std.detach().numpy(), **{f"w{i}": a for i, (a, _) in enumerate(w)},
             **{f"b{i}": b for i, (_, b) in enumerate(w)})


def load_weights(path):
    z = np.load(path)
    return [(z[f"w{i}"], z[f"b{i}"]) for i in range(3)]


class Log:
    """One csv file, flushed after every row."""

    def __init__(self, path):
        self.file, self.writer = open(path, "w", newline=""), None

    def write(self, **row):
        row = {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()


def log_prob(actor, log_std, obs, act):
    """Gaussian clipped to [-1, 1]: density inside, the whole tail's probability at a limit."""
    mean, std = actor(obs), log_std.exp()
    z = (act - mean) / std
    inside = -0.5 * z ** 2 - log_std - 0.9189385
    upper = torch.special.log_ndtr((mean - 1.0) / std)
    lower = torch.special.log_ndtr((-1.0 - mean) / std)
    return torch.where(act >= 0.999, upper, torch.where(act <= -0.999, lower, inside)).sum(-1)


def pad(obs, flag=None):
    """State -> discriminator input; flag marks an absorbing state."""
    out = torch.zeros(len(obs), D_IN)
    out[:, :OBS_DIM] = obs
    if flag is not None:
        absorbed = flag > 0
        out[absorbed] = 0.0
        out[flag == 1, GOAL_FLAG] = 1.0
        out[flag == 2, CRASH_FLAG] = 1.0
    return out


class GAIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = mlp(D_IN + ACT_DIM, 1)

    def logit(self, s, a, s_next, logp):
        return self.f(torch.cat([s, a], 1)).squeeze(1)

    def reward(self, s, a, s_next, logp):
        return nn.functional.softplus(self.logit(s, a, s_next, logp))


class AIRL(nn.Module):
    def __init__(self):
        super().__init__()
        self.g, self.h = mlp(D_IN, 1), mlp(D_IN, 1)

    def logit(self, s, a, s_next, logp):
        f = self.g(s) + GAMMA * self.h(s_next) - self.h(s)
        return f.squeeze(1) - logp

    def reward(self, s, a, s_next, logp):
        return self.logit(s, a, s_next, logp)


def transitions(obs, act, next_obs, end, logp):
    """(s, a, s', logp) for the discriminator, plus one absorbing self-loop per ending."""
    s, s_next = pad(obs), pad(next_obs, end)
    loops = end[end > 0]
    if len(loops):
        a_state = pad(torch.zeros(len(loops), OBS_DIM), loops)
        s, s_next = torch.cat([s, a_state]), torch.cat([s_next, a_state])
        act = torch.cat([act, torch.zeros(len(loops), ACT_DIM)])
        logp = torch.cat([logp, torch.zeros(len(loops))])
    return s, act, s_next, logp


def rewards_for(disc, data, obs, act, next_obs, term, logp):
    """Reward per step; an ending adds the discounted value of staying in its absorbing state."""
    with torch.no_grad():
        reward = disc.reward(pad(obs), act, pad(next_obs, term), logp).clamp(-10, 10)
        tail = torch.zeros(3)
        for flag in (1, 2):
            a_state = pad(torch.zeros(1, OBS_DIM), torch.tensor([flag]))
            r = disc.reward(a_state, torch.zeros(1, ACT_DIM), a_state, torch.zeros(1)).clamp(-10, 10)
            tail[flag] = r.item() / (1 - GAMMA)
    return reward, tail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", required=True, choices=["bc", "gail", "airl", "ppo"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3_000_000, help="simulator steps (gail / airl)")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=10, help="iterations between validations")
    parser.add_argument("--name")
    parser.add_argument("--init", help="start the policy from this .npz (a behaviour cloning model)")
    args = parser.parse_args()
    out = os.path.join(RUNS, args.name or f"{args.algo}_seed{args.seed}")
    os.makedirs(out, exist_ok=True)

    workers = Workers(args.workers, args.seed)           # start before torch uses threads
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(4)
    data = {k: torch.from_numpy(v) for k, v in expert.load("train").items()}
    val_data = {k: torch.from_numpy(v) for k, v in expert.load("val").items()}
    val_jobs = [(r["scenario"], int(r["seed"])) for r in expert.split_rows("val")]

    actor, critic = mlp(OBS_DIM, ACT_DIM), mlp(OBS_DIM, 1)
    log_std = nn.Parameter(torch.full((ACT_DIM,), INIT_LOG_STD if args.init else -1.0))
    if args.init:
        layers = [m for m in actor if isinstance(m, nn.Linear)]
        with torch.no_grad():
            for layer, (w, b) in zip(layers, load_weights(args.init)):
                layer.weight.copy_(torch.from_numpy(w.T.copy()))
                layer.bias.copy_(torch.from_numpy(b.copy()))
    train_log, val_log = Log(os.path.join(out, "train.csv")), Log(os.path.join(out, "val.csv"))
    extra = {}                                   # filled by the trainer, saved in full checkpoints
    best, began = (-1.0, 0.0), time.time()

    def validate(iteration, steps, disc_scores=None):
        nonlocal best
        rows = workers.evaluate(weights_of(actor), val_jobs)
        result = [r["outcome"] for r in rows]
        good = [r for r in rows if r["outcome"] == "success"]
        success, crash = result.count("success") / len(result), result.count("collision") / len(result)
        with torch.no_grad():
            mse = ((actor(val_data["obs"]).clamp(-1, 1) - val_data["act"]) ** 2).mean().item()
            nll = -log_prob(actor, log_std, val_data["obs"], val_data["act"]).mean().item()
        val_log.write(iteration=iteration, steps=steps, success=success, collision=crash,
                      timeout=1 - success - crash,
                      time_s=float(np.mean([r["time_s"] for r in good])) if good else "",
                      path_m=float(np.mean([r["path_m"] for r in good])) if good else "",
                      spl=float(np.mean([r["spl"] for r in rows])),
                      min_clearance_m=float(np.mean([r["min_clearance_m"] for r in rows])),
                      turn_change=float(np.mean([r["turn_change"] for r in rows])),
                      val_action_mse=mse, val_nll=nll,
                      **(disc_scores or {"disc_val_loss": "", "disc_val_accuracy": ""}),
                      minutes=(time.time() - began) / 60)
        save(os.path.join(out, f"ckpt_{iteration:04d}.npz"), actor, log_std)
        torch.save({"actor": actor.state_dict(), "log_std": log_std.detach(), "iteration": iteration,
                    **{k: v.state_dict() for k, v in extra.items()}},
                   os.path.join(out, f"ckpt_{iteration:04d}.pt"))
        if (success, -crash) > best:
            best = (success, -crash)
            save(os.path.join(out, "best.npz"), actor, log_std)
        print(f"{args.algo} seed {args.seed} it {iteration} steps {steps} val success {success:.2f} "
              f"collision {crash:.2f} mse {mse:.4f} ({(time.time() - began) / 60:.1f} min)", flush=True)

    if args.algo == "bc":
        optimiser = torch.optim.Adam(actor.parameters(), lr=1e-3)
        n = len(data["obs"])
        for epoch in range(1, 201):
            losses = []
            for index in torch.randperm(n).split(BATCH):
                loss = ((actor(data["obs"][index]) - data["act"][index]) ** 2).mean()
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                losses.append(loss.item())
            with torch.no_grad():
                val_mse = ((actor(val_data["obs"]) - val_data["act"]) ** 2).mean().item()
            train_log.write(iteration=epoch, steps=0, train_loss=float(np.mean(losses)), val_loss=val_mse)
            if epoch % 20 == 0:
                validate(epoch, 0)
        workers.stop()
        return

    disc = AIRL() if args.algo == "airl" else GAIL()
    extra.update(critic=critic, discriminator=disc)
    opt_actor = torch.optim.Adam(list(actor.parameters()) + [log_std], lr=3e-4)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=1e-3)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=3e-4, weight_decay=1e-3)
    extra.update(opt_actor=opt_actor, opt_critic=opt_critic, opt_disc=opt_disc)
    mean, var = 0.0, 1.0                              # running scale of the returns, for the critic
    iterations = args.steps // ROLLOUT
    expert_end = data["end"]
    validate(0, 0)                                    # the starting policy
    for iteration in range(1, iterations + 1):
        batch, finished = workers.collect(weights_of(actor), log_std.detach().numpy().copy(), ROLLOUT)
        obs, act = torch.from_numpy(batch["obs"]), torch.from_numpy(batch["act"])
        next_obs = torch.from_numpy(batch["next_obs"])
        term, trunc = torch.from_numpy(batch["term"]), torch.from_numpy(batch["trunc"])
        with torch.no_grad():                    # same weights that collected the batch
            logp = log_prob(actor, log_std, obs, act)

        # ---- discriminator: expert against what the policy just did
        index = torch.randint(0, len(data["obs"]), (ROLLOUT,))
        with torch.no_grad():
            expert_logp = log_prob(actor, log_std, data["obs"][index], data["act"][index])
        real = transitions(data["obs"][index], data["act"][index], data["next_obs"][index],
                           expert_end[index], expert_logp)
        fake = transitions(obs, act, next_obs, term, logp)
        correct, disc_losses = [], []
        for _ in range(40):
            i = torch.randint(0, len(real[0]), (BATCH,))
            j = torch.randint(0, len(fake[0]), (BATCH,))
            d_real = disc.logit(*(x[i] for x in real))
            d_fake = disc.logit(*(x[j] for x in fake))
            loss = (nn.functional.binary_cross_entropy_with_logits(d_real, torch.ones(BATCH))
                    + nn.functional.binary_cross_entropy_with_logits(d_fake, torch.zeros(BATCH)))
            opt_disc.zero_grad()
            loss.backward()
            opt_disc.step()
            disc_losses.append(loss.item())
            correct.append(((d_real > 0).float().mean().item() + (d_fake < 0).float().mean().item()) / 2)

        # ---- rewards, advantages
        reward, tail = rewards_for(disc, batch, obs, act, next_obs, term, logp)
        if args.algo == "ppo":      # diagnostic only, not part of the comparison: hand-written reward
            progress = (obs[:, 0] - next_obs[:, 0]) * 10          # metres closer to the goal
            reward = torch.where(term == 1, 10.0, torch.where(term == 2, -10.0, progress))
            tail = torch.zeros(3)
        scale = var ** 0.5 + 1e-6
        with torch.no_grad():
            value = critic(obs).squeeze(1) * scale + mean
            next_value = critic(next_obs).squeeze(1) * scale + mean
        next_value = torch.where(term > 0, tail[term], next_value)
        ends = (term > 0) | trunc
        advantage, running = torch.zeros(len(obs)), 0.0
        delta = reward + GAMMA * next_value - value
        for t in range(len(obs) - 1, -1, -1):
            running = delta[t].item() + GAMMA * LAM * (0.0 if ends[t] else running)
            advantage[t] = running
        returns = advantage + value
        mean, var = 0.9 * mean + 0.1 * returns.mean().item(), 0.9 * var + 0.1 * returns.var().item()
        scale = var ** 0.5 + 1e-6
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)

        # ---- PPO
        policy_losses, value_losses = [], []
        for _ in range(EPOCHS):
            for i in torch.randperm(len(obs)).split(BATCH):
                ratio = (log_prob(actor, log_std, obs[i], act[i]) - logp[i]).exp()
                gain = torch.min(ratio * advantage[i], ratio.clamp(1 - CLIP, 1 + CLIP) * advantage[i])
                policy_loss = -gain.mean()
                if not (args.init and iteration <= CRITIC_ONLY):     # let the critic catch up first
                    opt_actor.zero_grad()
                    policy_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    opt_actor.step()
                value_loss = ((critic(obs[i]).squeeze(1) - (returns[i] - mean) / scale) ** 2).mean()
                opt_critic.zero_grad()
                value_loss.backward()
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt_critic.step()
                with torch.no_grad():
                    log_std.clamp_(-2.0, MAX_INIT_LOG_STD if args.init else 0.0)

        with torch.no_grad():
            train_mse = ((actor(data["obs"][index]).clamp(-1, 1) - data["act"][index]) ** 2).mean().item()
            val_mse = ((actor(val_data["obs"]).clamp(-1, 1) - val_data["act"]) ** 2).mean().item()
        count = max(len(finished), 1)
        train_log.write(iteration=iteration, steps=iteration * ROLLOUT,
                        disc_loss=float(np.mean(disc_losses)), disc_accuracy=float(np.mean(correct)),
                        policy_loss=float(np.mean(policy_losses)), value_loss=float(np.mean(value_losses)),
                        reward=reward.mean().item(), action_std=log_std.exp().mean().item(),
                        train_action_mse=train_mse, val_action_mse=val_mse,
                        practice_success=finished.count("success") / count,
                        practice_collision=finished.count("collision") / count,
                        practice_timeout=finished.count("timeout") / count)

        if iteration % args.eval_every == 0 or iteration == iterations or iteration == 1:
            # discriminator on validation expert steps (evenly spaced, so no random draws)
            with torch.no_grad():
                k = torch.arange(0, len(val_data["obs"]), max(1, len(val_data["obs"]) // 2048))
                v_logp = log_prob(actor, log_std, val_data["obs"][k], val_data["act"][k])
                v_real = disc.logit(*transitions(val_data["obs"][k], val_data["act"][k],
                                                 val_data["next_obs"][k], val_data["end"][k], v_logp))
                m = torch.arange(0, len(fake[0]), max(1, len(fake[0]) // len(v_real)))
                v_fake = disc.logit(*(x[m] for x in fake))
                v_loss = (nn.functional.binary_cross_entropy_with_logits(v_real, torch.ones(len(v_real)))
                          + nn.functional.binary_cross_entropy_with_logits(v_fake, torch.zeros(len(v_fake))))
                v_acc = ((v_real > 0).float().mean() + (v_fake < 0).float().mean()) / 2
            validate(iteration, iteration * ROLLOUT,
                     {"disc_val_loss": v_loss.item(), "disc_val_accuracy": v_acc.item()})
    workers.stop()


if __name__ == "__main__":
    main()
