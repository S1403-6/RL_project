"""Dataset: MOVING obstacles of one size; same expert and sensors as collect_samesize.

    ../../.venv/bin/python -m data.collect_moving_samesize     # safe to stop and rerun

Round obstacles of radius 0.25 m at constant speed; they bounce off walls and ignore the
robot. "mixed" adds static boxes of the same width. Nothing is uploaded.
"""
import argparse
import json
import math
import os
import random
from multiprocessing import Pool
import data.collect as collect
import data.collect_samesize as same        # plugs in the expert, EKF and sensors
import data.generate as generate
from data import scenarios as sc
from obstacles.dynamic import MovingObstacles
from obstacles.static import StaticObstacles

ENV, EXPERT = "moving_samesize", same.EXPERT
NAME = f"{ENV}_{EXPERT}"
RADIUS = same.HALF
TARGET = 100_000
OUT = os.path.join(os.path.dirname(same.OUT), NAME)


def build(name, seed):
    """-> (start, goal, [obstacle sets]); the same (name, seed) gives the same world."""
    rng = random.Random(f"samesize-{name}-{seed}")
    for _ in range(100):
        for _ in range(300):
            start, goal = sc.endpoints(rng)
            boxes = same.layout("sparse", rng, start, goal) if name == "mixed" else []
            if sc.reachable(start, goal, boxes):
                break
        items = [(x, y, vx, vy) for x, y, vx, vy, _ in sc.moving_items(name, rng, start, goal)
                 if sc.inside((x, y), RADIUS + 0.05)]
        if items:                       # short routes may leave no room for an obstacle
            break
    sets = []
    if boxes:
        sets.append(StaticObstacles([(x, y) for x, y, _ in boxes], RADIUS))
    if items:
        sets.append(MovingObstacles(items, RADIUS))
    return (start[0], start[1], rng.uniform(-math.pi, math.pi)), goal, sets


generate.build = build
collect.ENVIRONMENTS[ENV] = sc.MOVING


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    if os.path.exists(os.path.join(args.out, NAME + ".tar")):
        raise SystemExit(f"already made: {args.out}/{NAME}.tar (delete it to make it again)")
    os.makedirs(args.out, exist_ok=True)
    workers = max(1, os.cpu_count() - 2)
    with Pool(workers) as pool:
        total = collect.make_dataset(pool, workers, EXPERT, ENV, args.out, args.target, False, True)
    with open(os.path.join(args.out, NAME + ".info.json"), "w") as f:
        json.dump({"dataset": NAME, "successful_steps": total, "expert": "Lyapunov + CBF + escape step",
                   "localization": "EKF: encoders + gyro + lidar on arena walls",
                   "obstacle_input": "tracked from lidar (sensor only)", "obstacles": "moving cylinders",
                   "radius_m": RADIUS, "shares": sc.MOVING}, f, indent=1)
