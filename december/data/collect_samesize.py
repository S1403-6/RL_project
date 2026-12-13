"""Dataset: static obstacles of ONE size; expert = Lyapunov + CBF + escape, position from the EKF.

    ../../.venv/bin/python -m data.collect_samesize        # safe to stop and rerun

Sensor-only: the expert gets the goal, the EKF pose and obstacles tracked from the lidar.
Same file format as the other datasets. Nothing is uploaded; the data stays in
data/datasets_samesize/. Does not change generate.py or the older datasets.
"""
import argparse
import json
import math
import os
import random
from multiprocessing import Pool
import data.collect as collect
import data.generate as generate
from controllers import CONTROLLERS
from controllers.cbf_escape import CBFEscape
from data import scenarios as sc
from data.sensor_setups import SensorSuite
from localization.ekf import EKFLocalizer
from obstacles.static import StaticObstacles

ENV, EXPERT = "static_samesize", "lyapunov_cbf_ekf_escape"
NAME = f"{ENV}_{EXPERT}"
HALF = 0.25                      # every obstacle is a 0.5 x 0.5 m box
OUT = os.path.join(os.path.dirname(__file__), "datasets_samesize", NAME)
# share of the steps given to each kind of layout
SHARES = {"sparse": 0.15, "medium": 0.25, "crowded": 0.30, "clustered": 0.15,
          "barrier": 0.10, "u_trap": 0.05}


# ---------------------------------------------------------------- 1. random worlds
def layout(name, rng, start, goal):
    """-> [(x, y, half)], all with the same half size."""
    boxes = []

    def add(q, gap=0.65):
        """Place a box if it is inside the arena and clear of start, goal and other boxes."""
        if (sc.inside(q, HALF) and math.dist(q, start) > HALF + 0.6 and math.dist(q, goal) > HALF + 0.55
                and all(math.dist(q, (x, y)) > 2 * HALF + gap for x, y, _ in boxes)):
            boxes.append((q[0], q[1], HALF))

    def scatter(count, gap=0.65):
        """Half of the boxes near the straight route, half anywhere."""
        wanted = len(boxes) + count
        for _ in range(600):
            if len(boxes) >= wanted:
                break
            add(sc.between(rng, start, goal, 1.2) if rng.random() < 0.5 else sc.point(rng, 0.3), gap)

    if name in ("sparse", "medium", "crowded"):
        low, high = {"sparse": (2, 4), "medium": (5, 8), "crowded": (9, 13)}[name]
        scatter(rng.randint(low, high))
    elif name == "clustered":
        for _ in range(rng.randint(2, 3)):
            cx, cy = sc.between(rng, start, goal, 1.0)
            for _ in range(rng.randint(2, 4)):                 # boxes in a cluster may touch
                add((cx + rng.uniform(-0.7, 0.7), cy + rng.uniform(-0.7, 0.7)), gap=-0.05)
        scatter(rng.randint(0, 2))
    else:                                                      # barrier / u_trap
        mx, my = (start[0] + goal[0]) / 2, (start[1] + goal[1]) / 2
        d = math.dist(start, goal)
        ux, uy = (goal[0] - start[0]) / d, (goal[1] - start[1]) / d     # along the route
        nx, ny = -uy, ux                                                # across it
        if name == "barrier":                                  # a wall of boxes with a hole
            hole = rng.uniform(-1.0, 1.0)
            for i in range(-4, 5):
                s = i * 0.5
                if abs(s - hole) > 0.8 and abs(s) < rng.uniform(1.4, 2.2):
                    add((mx + nx * s, my + ny * s), gap=-0.1)
        else:                                                  # a U opening towards the start
            for i in (-1, 0, 1):
                add((mx + nx * i * 0.5, my + ny * i * 0.5), gap=-0.1)
            for side in (-0.5, 0.5):
                add((mx + nx * side - ux * 0.55, my + ny * side - uy * 0.55), gap=-0.1)
        scatter(rng.randint(0, 3))
    return boxes


def build(name, seed):
    """-> (start, goal, [StaticObstacles]); the same (name, seed) gives the same world."""
    rng = random.Random(f"samesize-{name}-{seed}")
    for _ in range(300):
        start, goal = sc.endpoints(rng)
        boxes = layout(name, rng, start, goal)
        if boxes and sc.reachable(start, goal, boxes):         # a way through must exist
            break
    else:
        boxes = []
    sets = [StaticObstacles([(x, y) for x, y, _ in boxes], HALF)] if boxes else []
    return (start[0], start[1], rng.uniform(-math.pi, math.pi)), goal, sets


# ---------------------------------------------------------------- 2. position from the EKF
_scan = {}                       # latest lidar scan of this process's running episode


class Sensors(SensorSuite):
    """The usual sensors, remembering the latest scan for the EKF."""

    def read(self):
        raw = super().read()
        _scan["now"] = raw["lidar"]
        return raw


class EKF(EKFLocalizer):
    """Same call as plain odometry, with the lidar scan added."""

    def update(self, dt, encoder, gyro=None):
        return super().update(dt, encoder, gyro, _scan["now"])


# ---------------------------------------------------------------- 3. plug into the generator
# (worker processes are forked, so they see these replacements)
CONTROLLERS[EXPERT] = CBFEscape
generate.build, generate.SensorSuite, generate.Odometry = build, Sensors, EKF
collect.ENVIRONMENTS[ENV] = SHARES


# ---------------------------------------------------------------- 4. collect
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=collect.TARGET, help="successful steps wanted")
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
                   "obstacle_input": "tracked from lidar (sensor only)", "obstacles": "static boxes",
                   "box_side_m": 2 * HALF, "shares": SHARES}, f, indent=1)
