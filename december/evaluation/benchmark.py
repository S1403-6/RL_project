"""Run every controller on the same scenarios and save a CSV.

    python -m evaluation.benchmark [--trials 20] [--only dwa cbf]
"""
import argparse
import csv
import datetime
from multiprocessing import Pool
from controllers import CONTROLLERS, make
from evaluation.kinematic import run, scenario


def trial(job):
    name, kind, seed = job
    result = run(make(name), scenario(kind, seed), seed=seed)
    return {"controller": name, "scenario": kind, "seed": seed, **result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--only", nargs="*", default=list(CONTROLLERS))
    args = parser.parse_args()
    jobs = [(n, k, s) for n in args.only for k in ("static", "dynamic") for s in range(args.trials)]
    with Pool() as pool:
        rows = pool.map(trial, jobs, chunksize=1)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    path = f"results/benchmark_{stamp}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'controller':16s} {'static: ok/hit/stuck':>22s} {'dynamic: ok/hit/stuck':>23s} {'ms/step':>8s}")
    for name in args.only:
        cells = []
        for kind in ("static", "dynamic"):
            got = [r["outcome"] for r in rows if r["controller"] == name and r["scenario"] == kind]
            cells.append("/".join(str(got.count(o)) for o in ("success", "collision", "timeout")))
        ms = [r["ms_per_step"] for r in rows if r["controller"] == name]
        print(f"{name:16s} {cells[0]:>22s} {cells[1]:>23s} {sum(ms) / len(ms):8.2f}")
    print("saved", path)


if __name__ == "__main__":
    main()
