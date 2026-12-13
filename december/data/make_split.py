"""Write split.csv (80/10/10 inside every scenario) for the finished datasets.

    ../../.venv/bin/python -m data.make_split

A world's part depends on its seed only, so both experts put it in the same part.
Failed episodes (collision or timeout) are then left out of split.csv; they stay in the
manifest and the .tar.
"""
import csv
import glob
import os
import random
import data.collect_expert as c


def split(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = []
    for scenario in dict.fromkeys(r["scenario"] for r in rows):
        mine = {int(r["seed"]): r for r in rows if r["scenario"] == scenario}
        seeds = sorted(mine)
        random.Random(f"split-{scenario}").shuffle(seeds)
        tenth = round(len(seeds) * 0.1)
        out += [{"file": mine[s]["file"], "scenario": scenario, "seed": s,
                 "split": "val" if i < tenth else "test" if i < 2 * tenth else "train"}
                for i, s in enumerate(seeds)]
    # parts are assigned first and failures removed after, so no world changes part
    ok = {r["file"] for r in rows if r["outcome"] == "success"}
    out = [r for r in out if r["file"] in ok]
    target = path.replace(".manifest.csv", ".split.csv")
    with open(target, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "scenario", "seed", "split"])
        writer.writeheader()
        writer.writerows(out)
    count = {p: sum(r["split"] == p for r in out) for p in ("train", "val", "test")}
    print(os.path.basename(target), count)


if __name__ == "__main__":
    for path in sorted(glob.glob(os.path.join(c.ROOT, "*", "*.manifest.csv"))):
        split(path)
