"""Simulate a fixed number of episodes per scenario with a memoryless Lyapunov expert.

    ../../.venv/bin/python -m data.collect_expert           # A* expert
    ../../.venv/bin/python -m data.collect_expert_edge      # expert without route search
    ../../.venv/bin/python -m data.make_split               # afterwards: split.csv

Seeds 0..N-1 of every scenario are simulated once and all are kept. The result of an
episode is never used to choose what is kept. Worlds come from data/worlds.py.
Each step stores policy_input, raw lidar / IMU / encoder readings, (v, w) and the truth.
Nothing is uploaded.
"""
import argparse
import csv
import json
import math
import os
import shutil
import tarfile
from multiprocessing import Pool
import data.collect_samesize as same             # EKF in place of plain odometry
import data.generate as generate
from data import worlds
from controllers import CONTROLLERS
from controllers.lyapunov_memoryless import LyapunovMemoryless

EXPERT = "lyapunov_memoryless"
SENSORS = "lidar_imu_encoder"
ROOT = os.path.join(os.path.dirname(__file__), "datasets_lyapunov")
SETS = {f"static_samesize_{EXPERT}": (worlds.build, worlds.STATIC),
        f"moving_samesize_{EXPERT}": (worlds.build, worlds.MOVING)}
CONTROLLERS[EXPERT] = LyapunovMemoryless


def collect(name, total, workers):
    build, scenarios = SETS[name]
    generate.build = build                       # set before the pool forks
    per = math.ceil(total / len(scenarios))
    home = os.path.join(ROOT, name)
    folder = os.path.join(home, "work", name)
    if os.path.exists(os.path.join(home, name + ".tar")):
        raise SystemExit(f"{name}: already made (delete it to make it again)")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    jobs = [(EXPERT, sc, SENSORS, seed, folder, 60.0, False, True) for sc in scenarios for seed in range(per)]
    with Pool(workers) as pool:
        rows = pool.map(generate.episode, jobs, chunksize=1)
    with open(os.path.join(folder, "manifest.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info = {"dataset": name, "expert": "Lyapunov, no decision memory (" + EXPERT + ")",
            "sensors": "lidar, IMU, wheel encoders", "localization": "EKF",
            "policy_input": "goal [distance, bearing]; pose [x, y, yaw]; nearest 12 obstacles "
                            "[ahead, left, v_ahead, v_left, radius]",
            "output": "v (m/s), w (rad/s)", "episodes": len(rows), "episodes_per_scenario": per,
            "steps": sum(r["steps"] for r in rows)}
    with open(os.path.join(home, name + ".info.json"), "w") as f:
        json.dump(info, f, indent=1)
    shutil.copy(os.path.join(folder, "manifest.csv"), os.path.join(home, name + ".manifest.csv"))
    with tarfile.open(os.path.join(home, name + ".part"), "w") as tar:
        tar.add(folder, arcname=name)
    os.replace(os.path.join(home, name + ".part"), os.path.join(home, name + ".tar"))
    shutil.rmtree(os.path.join(home, "work"))
    print(f"{name}: {len(rows)} episodes, {per} per scenario, {info['steps']} steps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=1000, help="episodes per dataset (rounded up per scenario)")
    args = parser.parse_args()
    for name in SETS:
        collect(name, args.total, max(1, os.cpu_count() - 2))
    print("ALL DONE")
