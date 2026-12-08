"""
collect_dataset.py
==================
Collects expert demonstrations with the (privileged) Lyapunov expert in the PyBullet
environment of airl_env.py, over randomized start / goal scenarios with the 15 dynamic
obstacles.

    python collect_dataset.py --episodes 600 --procs 8

* Scenario families cycle through airl_env.TRAIN_SCENARIOS; seeds 10000+ (evaluation uses 50000+).
* Per-episode exploration noise in [0, --noise] is added to the *executed* action, while the
  stored label is always the clean expert action at the visited state (widens the state
  coverage of the demonstrations, DART-style). Only successful episodes are kept.
* Observations are the raw 32-D camera features; obs_stats.npz (mean / std over the expert
  observations) is written next to the dataset and is used by every component for normalization.

Output: demo_dataset.npz with
    observations, next_observations   (N, 32) raw features
    actions_normalized                 (N, 2)  in [-1, 1]
    actions                            (N, 2)  physical (v, omega)
    dones                              (N,)    1 on the goal-reaching (terminal) transition
    episode_ids, scenario_ids, scenario_names
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

import airl_env as E

ROOT = os.path.dirname(os.path.abspath(__file__))


def _job(args):
    worker, episodes, noise = args
    env = E.AirlNavEnv(normalize_obs=False, seed=worker)
    rng = np.random.default_rng(worker + 12345)
    kept, tried = [], 0
    for ep_index in episodes:
        family = E.TRAIN_SCENARIOS[ep_index % len(E.TRAIN_SCENARIOS)]
        obs, _ = env.reset(seed=10_000 + ep_index, options={"scenario": family})
        level = noise * rng.random()
        O, A, N, D = [], [], [], []
        info = {}
        tried += 1
        while True:
            a_exp = env.expert_action()
            a_run = np.clip(a_exp + level * rng.normal(size=2), -1.0, 1.0) if level > 0 else a_exp
            nobs, _, term, trunc, info = env.step(a_run)
            O.append(obs); A.append(a_exp); N.append(nobs); D.append(float(term))
            obs = nobs
            if term or trunc:
                break
        if info.get("goal_reached"):
            kept.append(dict(obs=np.array(O), act=np.array(A), nobs=np.array(N), done=np.array(D),
                             family=family, ep=ep_index))
    env.close()
    return kept, tried


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.3)
    ap.add_argument("--out", default=os.path.join(ROOT, "demo_dataset.npz"))
    a = ap.parse_args()

    chunks = [list(range(i, a.episodes, a.procs * 4)) for i in range(a.procs * 4)]
    t0, eps, tried = time.time(), [], 0
    with mp.get_context("fork").Pool(a.procs) as pool:
        for k, (kept, n) in enumerate(pool.imap_unordered(_job, [(i, c, a.noise) for i, c in enumerate(chunks)])):
            eps += kept
            tried += n
            print(f"[{k + 1}/{len(chunks)}] kept {len(eps)}/{tried} episodes "
                  f"({sum(len(e['act']) for e in eps)} steps)  {time.time() - t0:.0f}s", flush=True)
    eps.sort(key=lambda e: e["ep"])
    names = list(E.TRAIN_SCENARIOS)
    obs = np.concatenate([e["obs"] for e in eps]).astype(np.float32)
    nobs = np.concatenate([e["nobs"] for e in eps]).astype(np.float32)
    act = np.concatenate([e["act"] for e in eps]).astype(np.float32)
    done = np.concatenate([e["done"] for e in eps]).astype(np.float32)
    ep_ids = np.concatenate([np.full(len(e["act"]), i) for i, e in enumerate(eps)]).astype(np.int32)
    sc_ids = np.concatenate([np.full(len(e["act"]), names.index(e["family"])) for e in eps]).astype(np.int32)
    phys = np.stack([0.5 * (act[:, 0] + 1.0) * E.MAX_LINEAR_VELOCITY, act[:, 1] * E.MAX_ANGULAR_VELOCITY], 1)
    np.savez(a.out, observations=obs, next_observations=nobs, actions_normalized=act, actions=phys.astype(np.float32),
             dones=done, episode_ids=ep_ids, scenario_ids=sc_ids, scenario_names=np.array(names))

    mean = obs.mean(0)
    std = np.maximum(obs.std(0), 1e-2)        # constant features (e.g. sector angles) stay 0 after normalization
    np.savez(os.path.join(os.path.dirname(a.out), E.OBS_STATS_PATH), mean=mean.astype(np.float32),
             std=std.astype(np.float32))

    per = {n: sum(e["family"] == n for e in eps) for n in names}
    print("=" * 70)
    print(f"saved {a.out}: {len(eps)} successful episodes / {tried} tried "
          f"(expert success incl. noise {len(eps) / max(tried, 1):.2f}), {len(act)} transitions")
    print("per scenario:", per)
    print(f"mean episode length {len(act) / max(len(eps), 1):.1f} control steps; goal visible in "
          f"{obs[:, 18].mean():.2f} of the frames")
    print(f"saved {E.OBS_STATS_PATH} (mean/std of the 32-D observation)")


if __name__ == "__main__":
    main()
