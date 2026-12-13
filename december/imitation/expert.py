"""Expert transitions from the train part of the dataset (cached in imitation/cache/)."""
import csv
import gzip
import json
import os
import tarfile
import numpy as np
from imitation.obs import DATASET, OBS_DIM, vector, to_action

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..", "data", "datasets_lyapunov", DATASET, DATASET)


def split_rows(part):
    with open(ROOT + ".split.csv") as f:
        return [r for r in csv.DictReader(f) if r["split"] == part]


def load(part):
    """-> dict of arrays: obs, act, next_obs, end (0 none, 1 the step reaches the goal)"""
    cache = os.path.join(HERE, "cache", f"{DATASET}_{part}.npz")
    if os.path.exists(cache):
        return dict(np.load(cache))
    wanted = {f"{DATASET}/{r['file']}" for r in split_rows(part)}
    obs, act, nxt, end = [], [], [], []
    with tarfile.open(ROOT + ".tar") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            rows = [json.loads(x) for x in gzip.decompress(tar.extractfile(member).read()).splitlines()]
            states = [vector(r["policy_input"]) for r in rows]
            for i, r in enumerate(rows):
                last = i == len(rows) - 1
                obs.append(states[i])
                act.append(to_action(r["output"]["v"], r["output"]["w"]))
                nxt.append(np.zeros(OBS_DIM, np.float32) if last else states[i + 1])
                end.append(1 if last else 0)
    data = {"obs": np.array(obs), "act": np.array(act), "next_obs": np.array(nxt), "end": np.array(end, np.int64)}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, **data)
    return data
