"""Score the trained models and the baselines on unseen worlds.

    python -m imitation.test

Two groups of worlds, never used in training or for picking checkpoints:
  test  the test part of split.csv (worlds the expert solved)
  new   seeds 100000+, 100 per static scenario, all kept  <- the fair comparison
For each model its best validation checkpoint (best.npz) is used, and for GAIL / AIRL also the last one. Also reports how far each
model's (v, w) is from the expert's on the recorded test steps.
Writes imitation/results/episodes.csv and summary.csv.
"""
import collections
import csv
import glob
import os
import numpy as np
from data import worlds
from imitation import expert
from imitation.env import Env
from imitation.obs import to_command
from imitation.train import RUNS, load_weights
from imitation.workers import as_policy, drive, mean_action
from controllers.lyapunov_edge import decide as expert_decide
from multiprocessing import Pool

RESULTS = os.path.join(os.path.dirname(__file__), "results")
NEW_PER_SCENARIO = 100


def straight(features):
    """Drive at the goal and ignore obstacles."""
    bearing = features["goal"][1]
    return 0.8 * max(0.0, np.cos(bearing)), float(np.clip(2.5 * bearing, -2, 2))


def policy_for(name):
    if name == "expert":
        return expert_decide
    if name == "straight":
        return straight
    return as_policy(load_weights(model_file(name)))


def model_file(name):
    """"run" is its best validation checkpoint, "run@last" its last one."""
    if name.endswith("@last"):
        return sorted(glob.glob(os.path.join(RUNS, name[:-5], "ckpt_*.npz")))[-1]
    return os.path.join(RUNS, name, "best.npz")


_env = None


def episode(job):
    global _env
    name, group, scenario, seed = job
    _env = _env or Env()
    row = drive(_env, policy_for(name), scenario, seed)
    return dict(row, model=name, group=group)


def main():
    models = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(RUNS, "*", "best.npz"))
                    if not os.path.basename(os.path.dirname(p)).startswith("pilot"))
    models += [m + "@last" for m in models if not m.startswith("bc")]
    test = [("test", r["scenario"], int(r["seed"])) for r in expert.split_rows("test")]
    new = [("new", s, 100000 + k) for s in worlds.STATIC for k in range(NEW_PER_SCENARIO)]
    names = ["expert", "straight"] + models
    with Pool(10) as pool:
        rows = pool.map(episode, [(n, *w) for n in names for w in test + new], chunksize=4)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "episodes.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    data = expert.load("test")
    error = {n: float(np.mean((np.clip(mean_action(load_weights(model_file(n)), data["obs"]), -1, 1)
                               - data["act"]) ** 2)) for n in models}
    summary = []
    for group in ("test", "new"):
        solved = {(r["scenario"], r["seed"]) for r in rows
                  if r["model"] == "expert" and r["group"] == group and r["outcome"] == "success"}
        print(f"\n{group} worlds")
        print(f"{'model':14s}{'worlds':>7s}{'success':>9s}{'collision':>11s}{'timeout':>9s}{'time_s':>8s}{'path_m':>8s}{'action mse':>12s}")
        for name in names:
            mine = [r for r in rows if r["model"] == name and r["group"] == group]
            c = collections.Counter(r["outcome"] for r in mine)
            good = [r for r in mine if r["outcome"] == "success"]
            line = {"group": group, "model": name, "worlds": len(mine),
                    **{k: round(c[k] / len(mine), 4) for k in ("success", "collision", "timeout")},
                    "time_s": round(float(np.mean([r["time_s"] for r in good])), 2) if good else "",
                    "path_m": round(float(np.mean([r["path_m"] for r in good])), 2) if good else "",
                    "spl": round(float(np.mean([r["spl"] for r in mine])), 4),
                    "min_clearance_m": round(float(np.mean([r["min_clearance_m"] for r in mine])), 4),
                    "turn_change": round(float(np.mean([r["turn_change"] for r in mine])), 4),
                    "action_mse": round(error[name], 5) if name in error and group == "test" else "",
                    "success_where_expert_succeeds": round(sum((r["scenario"], r["seed"]) in solved for r in good) / len(solved), 4)}
            summary.append(line)
            print(f"{name:14s}{line['worlds']:7d}{line['success']:9.1%}{line['collision']:11.1%}{line['timeout']:9.1%}"
                  f"{line['time_s']!s:>8}{line['path_m']!s:>8}{line['action_mse']!s:>12}")
        print("success by scenario")
        for s in worlds.STATIC:
            print(f"  {s:11s}" + "  ".join(
                f"{n}={np.mean([r['outcome'] == 'success' for r in rows if r['model'] == n and r['group'] == group and r['scenario'] == s]):.0%}"
                for n in names))
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
