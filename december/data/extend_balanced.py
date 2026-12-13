"""Grow the two same-size datasets to an equal number of successful episodes per scenario.

    ../../.venv/bin/python -m data.extend_balanced --total 1000

Existing episodes are kept (except ones with no obstacles), new seeds give new worlds,
and split.csv divides the successful episodes into train / val / test by scenario.
The previous .tar files are kept in datasets_samesize/_previous/.
"""
import argparse
import collections
import csv
import json
import math
import os
import random
import shutil
import tarfile
from multiprocessing import Pool
import data.collect_samesize as same
import data.generate as generate
static_build = same.build
import data.collect_moving_samesize as moving
from data.scenarios import MOVING

ROOT = os.path.dirname(same.OUT)
SETS = [(same.NAME, static_build, list(same.SHARES)), (moving.NAME, moving.build, list(MOVING))]


def meta_of(folder, row):
    with open(os.path.join(folder, row["file"].replace(".jsonl.gz", ".meta.json"))) as f:
        return json.load(f)


def obstacles_of(meta):
    return meta.get("obstacles", meta.get("obstacle_initial"))


def save(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grow(name, build, scenarios, total, workers):
    generate.build = build                      # set before the pool forks
    quota = math.ceil(total / len(scenarios))
    home = os.path.join(ROOT, name)
    work = os.path.join(ROOT, "_work")
    folder = os.path.join(work, name)
    previous = os.path.join(ROOT, "_previous")
    os.makedirs(previous, exist_ok=True)
    if not os.path.exists(os.path.join(previous, name + ".tar")):
        shutil.copy(os.path.join(home, name + ".tar"), previous)
    if not os.path.exists(folder):
        with tarfile.open(os.path.join(home, name + ".tar")) as tar:
            tar.extractall(work, filter="data")
    manifest = os.path.join(folder, "manifest.csv")
    with open(manifest) as f:
        rows = list(csv.DictReader(f))
    empty = [r for r in rows if not obstacles_of(meta_of(folder, r))]
    for r in empty:
        for path in (r["file"], r["file"].replace(".jsonl.gz", ".meta.json")):
            os.remove(os.path.join(folder, path))
    rows = [r for r in rows if r not in empty]
    save(manifest, rows)
    print(f"{name}: removed {len(empty)} episodes with no obstacles", flush=True)
    with Pool(workers) as pool:
        for scenario in scenarios:
            old = [r for r in rows if r["scenario"] == scenario]
            good = sum(r["outcome"] == "success" for r in old)
            seed = max((int(r["seed"]) + 1 for r in old), default=0)
            seed = max(seed, max((int(r["seed"]) + 1 for r in empty if r["scenario"] == scenario), default=0))
            while good < quota and seed < 5000:
                count = quota - good            # never more than needed, so the classes stay equal
                jobs = [(same.EXPERT, scenario, "all", s, folder, 60.0, False, True)
                        for s in range(seed, seed + count)]
                seed += count
                for row in pool.map(generate.episode, jobs, chunksize=1):
                    row = {k: str(v) for k, v in row.items()}
                    if not obstacles_of(meta_of(folder, row)):
                        raise SystemExit("an episode without obstacles was made: " + row["file"])
                    rows.append(row)
                    good += row["outcome"] == "success"
                save(manifest, rows)
            print(f"  {scenario}: {good} successful", flush=True)

    # every episode must be a different world
    worlds = collections.Counter()
    for r in rows:
        m = meta_of(folder, r)
        worlds[json.dumps([m["start"], m["goal"], obstacles_of(m)])] += 1
    repeated = sum(n - 1 for n in worlds.values())

    # split the successful episodes, separately within each scenario
    split = []
    for scenario in scenarios:
        files = sorted(r["file"] for r in rows if r["scenario"] == scenario and r["outcome"] == "success")
        random.Random(f"split-{scenario}").shuffle(files)
        tenth = round(len(files) * 0.1)
        for i, file in enumerate(files):
            part = "val" if i < tenth else "test" if i < 2 * tenth else "train"
            split.append({"file": file, "scenario": scenario, "split": part})
    save(os.path.join(folder, "split.csv"), split)

    part_file = os.path.join(work, name + ".part")
    with tarfile.open(part_file, "w") as tar:
        tar.add(folder, arcname=name)
    os.replace(part_file, os.path.join(home, name + ".tar"))
    for source, suffix in ((manifest, ".manifest.csv"), (os.path.join(folder, "split.csv"), ".split.csv")):
        shutil.copy(source, os.path.join(home, name + suffix))
    info_path = os.path.join(home, name + ".info.json")
    with open(info_path) as f:
        info = json.load(f)
    steps = sum(int(r["steps"]) for r in rows if r["outcome"] == "success")
    info.update(successful_steps=steps, successful_episodes=len(split), episodes=len(rows),
                successful_episodes_per_scenario=quota)
    info.pop("shares", None)
    with open(info_path, "w") as f:
        json.dump(info, f, indent=1)
    shutil.rmtree(folder)

    print(f"{name}: {len(rows)} episodes, {len(split)} successful, {steps} successful steps, "
          f"repeated worlds {repeated}")
    print("  split", dict(collections.Counter(s["split"] for s in split)))
    for scenario in scenarios:
        mine = [r for r in rows if r["scenario"] == scenario]
        ok = [int(r["steps"]) for r in mine if r["outcome"] == "success"]
        print(f"  {scenario:15s} episodes {len(mine):4d} success {len(ok):4d} steps {sum(ok):6d} "
              f"{dict(collections.Counter(r['outcome'] for r in mine))}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=1000, help="successful episodes per dataset")
    args = parser.parse_args()
    for name, build, scenarios in SETS:
        grow(name, build, scenarios, args.total, max(1, os.cpu_count() - 2))
    os.rmdir(os.path.join(ROOT, "_work"))
    print("ALL DONE")
