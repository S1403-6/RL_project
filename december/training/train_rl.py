"""Train the RL policy with the cross-entropy method (evolutionary policy search).

    python -m training.train_rl [--iterations 60]
Training seeds start at 1000, so the benchmark seeds (0..) stay unseen.
"""
import argparse
import json
import math
import random
from multiprocessing import Pool
import config as cfg
from controllers.rl import RLPolicy, SIZE, WEIGHTS
from evaluation.kinematic import run, scenario


def score(job):
    theta, seeds = job
    total = 0.0
    for seed in seeds:
        kind = "static" if seed % 2 else "dynamic"
        r = run(RLPolicy(theta), scenario(kind, seed), seed=seed, max_time=25.0, dt=0.1)
        straight = math.dist(cfg.START[:2], cfg.GOAL)
        total += min(r["path_m"], straight) / straight
        if r["outcome"] == "success":
            total += 3.0 - r["time_s"] / 25.0 + min(r["min_clearance_m"], 0.2)
        elif r["outcome"] == "collision":
            total -= 1.0
    return total / len(seeds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=60)
    args = parser.parse_args()
    rng = random.Random(1)
    mean, std = [0.0] * SIZE, [0.8] * SIZE
    with Pool() as pool:
        for it in range(args.iterations):
            seeds = [1000 + rng.randrange(5000) for _ in range(8)]
            population = [[rng.gauss(m, s) for m, s in zip(mean, std)] for _ in range(64)]
            scores = pool.map(score, [(t, seeds) for t in population])
            ranked = sorted(zip(scores, range(64)), reverse=True)
            elite = [population[i] for _, i in ranked[:10]]
            mean = [sum(col) / len(elite) for col in zip(*elite)]
            extra = max(0.02, 0.2 * (1 - it / args.iterations))
            std = [math.sqrt(sum((v - m) ** 2 for v in col) / len(elite)) + extra
                   for col, m in zip(zip(*elite), mean)]
            if it % 5 == 0 or it == args.iterations - 1:
                print(f"iteration {it:3d}  best {ranked[0][0]:.2f}  mean policy {score((mean, seeds)):.2f}", flush=True)
                with open(WEIGHTS, "w") as f:
                    json.dump(mean, f)


if __name__ == "__main__":
    main()
