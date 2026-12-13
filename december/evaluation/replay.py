"""Test a policy (AIRL, GAIL, ...) against the recorded expert episodes.

A policy is any function  features -> (v, w)  where features is the dict stored as
"policy_input" (goal, pose, obstacles). Name it as module:function.

    # test 1, same inputs: the policy predicts (v, w) on the recorded steps
    python -m evaluation.replay predict --set static --policy my_model:act
    # test 2, same worlds: the policy drives, its sensor readings differ once it moves differently
    python -m evaluation.replay drive --set moving --policy my_model:act

--expert astar (default) or edge picks which expert's datasets are used.
Without --policy the expert itself is used (predict: error 0; drive: same outcomes).
"""
import argparse
import collections
import csv
import gzip
import importlib
import json
import math
import os
import tarfile
import tempfile
from multiprocessing import Pool
import data.collect_expert as expert_data
import data.generate as generate
from controllers import CONTROLLERS
from controllers.lyapunov_memoryless import LyapunovMemoryless, decide


def use(expert):
    """Point at one expert's datasets -> its decision function."""
    if expert == "astar":
        return decide
    import data.collect_expert_edge          # switches expert_data to the edge-rule sets
    from controllers.lyapunov_edge import decide as edge
    return edge


def load(spec, default):
    if not spec:
        return default
    module, name = spec.split(":")
    return getattr(importlib.import_module(module), name)


def episodes(name, split):
    """Yield (split row, recorded steps, meta) from the dataset's .tar."""
    home = os.path.join(expert_data.ROOT, name)
    with open(os.path.join(home, name + ".split.csv")) as f:
        wanted = [r for r in csv.DictReader(f) if r["split"] == split]
    with tarfile.open(os.path.join(home, name + ".tar")) as tar:
        for r in wanted:
            path = f"{name}/{r['file']}"
            rows = [json.loads(line) for line in gzip.decompress(tar.extractfile(path).read()).splitlines()]
            meta = json.load(tar.extractfile(path.replace(".jsonl.gz", ".meta.json")))
            yield r, rows, meta


def predict(name, split, policy):
    dv, dw = [], []
    for _, rows, _ in episodes(name, split):
        for row in rows:
            v, w = policy(row["policy_input"])
            dv.append(abs(v - row["output"]["v"]))
            dw.append(abs(w - row["output"]["w"]))
    close = sum(a < 0.05 and b < 0.1 for a, b in zip(dv, dw))
    print(f"{name} [{split}] {len(dv)} steps: mean |v error| {sum(dv) / len(dv):.4f} m/s, "
          f"mean |w error| {sum(dw) / len(dw):.4f} rad/s, close to the expert on {100 * close / len(dv):.1f}%")


def drive(name, split, policy, workers):
    CONTROLLERS["replay"] = lambda: LyapunovMemoryless(policy)
    generate.build = expert_data.SETS[name][0]
    recorded = {(r["scenario"], meta["seed"]): meta for r, _, meta in episodes(name, split)}
    with tempfile.TemporaryDirectory() as out:
        jobs = [("replay", scenario, expert_data.SENSORS, seed, out, 60.0, False, True)
                for scenario, seed in recorded]
        with Pool(workers) as pool:
            rows = pool.map(generate.episode, jobs, chunksize=1)
    result = collections.Counter(r["outcome"] for r in rows)
    same = sum(r["steps"] == recorded[r["scenario"], r["seed"]]["steps"]
               and r["outcome"] == recorded[r["scenario"], r["seed"]]["outcome"] for r in rows)
    print(f"{name} [{split}] {len(rows)} worlds: "
          + ", ".join(f"{k} {100 * v / len(rows):.1f}%" for k, v in result.items())
          + f"; same outcome and length as the recording in {same}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", choices=["predict", "drive"])
    parser.add_argument("--set", choices=["static", "moving"], default="static")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--expert", choices=["astar", "edge"], default="astar")
    parser.add_argument("--policy", help="module:function; default is the expert")
    args = parser.parse_args()
    expert = use(args.expert)
    name = f"{args.set}_samesize_{expert_data.EXPERT}"
    if args.test == "predict":
        predict(name, args.split, load(args.policy, expert))
    else:
        drive(name, args.split, load(args.policy, expert), max(1, os.cpu_count() - 2))
