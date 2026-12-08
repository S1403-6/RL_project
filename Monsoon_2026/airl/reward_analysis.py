"""
reward_analysis.py
==================
Is the learned reward meaningful?  Scores rollouts of known quality with the learned rewards of
AIRL and GAIL and compares them against privileged ground truth (never used in training).

    python reward_analysis.py --episodes 30

Sources: expert, expert_noisy (action noise 0.3), expert_bad (noise 0.8), random, and each
method's own trained policy. Scored reward:
    AIRL  f(s,a,s') = g(s) + gamma h(s') - h(s)   and the disentangled state reward g(s)
    GAIL  -log(1 - D(s,a))
A meaningful reward should rank expert > noisy > bad > random (AUC > 0.5), correlate with
clearance to obstacles and with progress to the goal, and drop just before collisions.

Outputs: results/airl/reward_airl.json, results/gail/reward_gail.json,
         results/comparison/reward_comparison.md
"""
import argparse
import json
import os

import numpy as np
import torch

import airl_env as E
import paths
from adversarial_trainer import ABSORBING, OBS_DIM

paths.use_method_dirs()
from airl_discriminator import AIRLDiscriminator  # noqa: E402
from discriminator import GAILDiscriminator  # noqa: E402

RESULTS = paths.RESULTS_COMPARISON
METHODS = {
    "airl": (AIRLDiscriminator, paths.AIRL_PREFIX),
    "gail": (GAILDiscriminator, paths.GAIL_PREFIX),
}
NOISE = {"expert": 0.0, "expert_noisy": 0.3, "expert_bad": 0.8}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(allv)) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def rollouts(source, env, n, policy=None, seed0=90_000):
    rng = np.random.default_rng(seed0)
    recs = []
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i, options={"scenario": E.TRAIN_SCENARIOS[i % len(E.TRAIN_SCENARIOS)]})
        ep = []
        while True:
            if source in NOISE:
                a = np.clip(env.expert_action() + NOISE[source] * rng.normal(size=2), -1, 1)
            elif source == "random":
                a = rng.uniform(-1, 1, 2)
            else:
                a = policy.predict(obs, deterministic=False)[0]
            prev = env.previous_distance
            nobs, _, term, trunc, info = env.step(a)
            ep.append(dict(s=obs, a=np.asarray(a, np.float32), s2=nobs, term=float(term),
                           clear=min(info["min_obstacle_distance"] - E.COLLISION_THRESHOLD, 3.0),
                           prog=prev - info["dist"], coll=info["collision"] or info["wall_hit"]))
            obs = nobs
            if term or trunc:
                break
        for k, r in enumerate(ep):          # steps-to-collision (for the "drops before collision" test)
            r["pre_coll"] = bool(ep[-1]["coll"] and len(ep) - 1 - k < 5)
        recs += ep
    return recs


@torch.no_grad()
def score(disc, recs, state_only=False):
    S = torch.as_tensor(np.array([np.r_[r["s"], 0.0] for r in recs], np.float32))
    S2 = torch.as_tensor(np.array([ABSORBING if r["term"] else np.r_[r["s2"], 0.0] for r in recs], np.float32))
    A = torch.as_tensor(np.array([r["a"] for r in recs]))
    if state_only:
        return disc.state_reward(S).numpy()
    if disc.kind == "airl":
        return disc.f(S, A, S2).numpy()
    return disc.reward(S, A, S2).numpy()


def analyse(name, disc, recs_by_src, state_only=False):
    sc = {src: score(disc, recs, state_only) for src, recs in recs_by_src.items()}
    allrec = [r for recs in recs_by_src.values() for r in recs]
    allr = np.concatenate([sc[s] for s in recs_by_src])
    clear = np.array([r["clear"] for r in allrec])
    prog = np.array([r["prog"] for r in allrec])
    pre = np.array([r["pre_coll"] for r in allrec])
    out = {f"mean_{s}": float(v.mean()) for s, v in sc.items()}
    for s in ("expert_noisy", "expert_bad", "random", "policy"):
        out[f"auc_expert_vs_{s}"] = auc(sc["expert"], sc[s])
    out["spearman_vs_clearance"] = spearman(allr, clear)
    out["spearman_vs_goal_progress"] = spearman(allr, prog)
    # standardised reward in the 5 steps before a collision (negative = reward drops before crashes)
    z = (allr - allr.mean()) / (allr.std() + 1e-8)
    out["z_reward_before_collision"] = float(z[pre].mean()) if pre.any() else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--which", default="best", choices=["best", "final"])
    a = ap.parse_args()
    paths.ensure_result_dirs()
    from stable_baselines3 import PPO
    env = E.AirlNavEnv()
    base = {s: rollouts(s, env, a.episodes) for s in ("expert", "expert_noisy", "expert_bad", "random")}
    summary = {}
    for name, (cls, prefix) in METHODS.items():
        suf = "_best" if a.which == "best" else ""
        if not os.path.exists(prefix + f"_discriminator{suf}.pth"):
            print("skip", name)
            continue
        disc = cls(OBS_DIM, 2)
        disc.load_state_dict(torch.load(prefix + f"_discriminator{suf}.pth"))
        disc.eval()
        pol = PPO.load(prefix + suf, device="cpu")
        recs = dict(base, policy=rollouts("policy", env, a.episodes, pol))
        res = {"reward": analyse(name, disc, recs)}
        if name == "airl":
            res["state_reward_g"] = analyse(name, disc, recs, state_only=True)
        json.dump(res, open(os.path.join(paths.RESULT_DIRS[name], f"reward_{name}.json"), "w"), indent=1)
        summary[name] = res
        print(name, json.dumps(res, indent=1), flush=True)
    keys = ["auc_expert_vs_expert_noisy", "auc_expert_vs_expert_bad", "auc_expert_vs_random", "auc_expert_vs_policy",
            "spearman_vs_clearance", "spearman_vs_goal_progress", "z_reward_before_collision"]
    rows = [("AIRL f(s,a,s')", summary.get("airl", {}).get("reward")),
            ("AIRL g(s)", summary.get("airl", {}).get("state_reward_g")),
            ("GAIL -log(1-D)", summary.get("gail", {}).get("reward"))]
    md = ["| learned reward | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    md += [f"| {n} | " + " | ".join(f"{r[k]:+.3f}" for k in keys) + " |" for n, r in rows if r]
    open(os.path.join(RESULTS, "reward_comparison.md"), "w").write(
        f"Learned-reward diagnostics ({a.episodes} episodes per source). AUC > 0.5 = expert ranked higher; "
        "positive Spearman = reward rises with clearance / goal progress; negative z = reward drops in the "
        "5 steps before a collision.\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
