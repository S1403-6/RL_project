"""Random layouts and moving obstacles: which parts help?

    ../../.venv/bin/python -m evaluation.stress --seeds 20

Each scenario + seed (from data/scenarios.py) is the same world for every setup.
"""
import argparse
import csv
import math
from multiprocessing import Pool
import config as cfg
import controllers.cbf as cbf_module
from controllers.base import Observation
from controllers.cbf import CBFFilter
from controllers.cbf_escape import CBFEscape
from data.scenarios import build, set_arena
from localization.ekf import EKFLocalizer
from localization.odometry import Odometry
from perception import LidarObstacleTracker
from sensors.encoder import WheelEncoder
from sensors.imu import IMU
from sensors.lidar import Lidar
from sim.robot import Robot
from sim.world import World

SCENARIOS = ["sparse", "medium", "crowded", "clustered", "barrier", "u_trap",
             "moving_sparse", "moving_crowded", "moving_fast", "crossing", "head_on", "mixed"]
MOVING = SCENARIOS[6:]
# name: (use EKF, controller, exact obstacle states, safety margin in m)
SETUPS = {
    "original":        (False, CBFFilter, False, 0.08),
    "ekf":             (True,  CBFFilter, False, 0.08),
    "ekf_escape":      (True,  CBFEscape, False, 0.08),
    "ekf_escape_m25":  (True,  CBFEscape, False, 0.25),
    "exact_obstacles": (True,  CBFEscape, True,  0.08),     # not sensor-only: a reference
}


def episode(job):
    setup, scenario, seed = job
    use_ekf, make_controller, exact, cbf_module.MARGIN = SETUPS[setup]
    set_arena()
    start, goal, sets = build(scenario, seed)
    world = World(gui=False)
    robot = Robot(world, pose=start)
    for s in sets:
        s.spawn(world)
    world.step(120)
    encoder, imu, lidar = WheelEncoder(robot), IMU(robot, seed=seed), Lidar(robot, seed=seed)
    localizer = (EKFLocalizer if use_ekf else Odometry)(start=robot.true_pose())
    tracker, controller = LidarObstacleTracker(), make_controller()
    controller.reset()
    pose, scan, outcome, frames = robot.true_pose(), lidar.read(), "timeout", []
    for step in range(int(60 / cfg.CONTROL_DT)):
        states = [o for s in sets for o in s.states()]
        seen = states if exact else tracker.update(scan, pose, cfg.CONTROL_DT)
        v, w = controller.act(Observation(pose, goal, scan, seen))
        robot.drive(v, w)
        for s in sets:
            s.update(cfg.CONTROL_DT)
        world.step()
        scan = lidar.read()
        readings = dict(encoder=encoder.read(), gyro=imu.read()["gyro"][2])
        if use_ekf:
            readings["scan"] = scan
        pose = localizer.update(cfg.CONTROL_DT, **readings)
        true = robot.true_pose()
        frames.append([round(a, 3) for a in (*true, *pose)]
                      + [[[round(o[0], 3), round(o[1], 3), round(o[4], 3)] for s in sets for o in s.states()]])
        if any(c[2] != 0 for c in world_contacts(world, robot)):
            outcome = "collision"
            break
        if math.dist(pose[:2], goal) < cfg.GOAL_TOLERANCE:
            # scored by the TRUE position
            outcome = "success" if math.dist(true[:2], goal) < cfg.GOAL_TOLERANCE + 0.1 else "false_arrival"
            break
    world.close()
    row = {"setup": setup, "scenario": scenario, "seed": seed, "outcome": outcome,
           "time_s": round((step + 1) * cfg.CONTROL_DT, 2),
           "final_error_m": round(math.dist(true[:2], pose[:2]), 4)}
    return row, {"frames": frames, "goal": goal, "outcome": outcome}


def world_contacts(world, robot):
    import pybullet as p
    return p.getContactPoints(bodyA=robot.body, physicsClientId=world.client)


def row_only(job):
    return episode(job)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=200000)
    parser.add_argument("--out", default="results/stress.csv")
    args = parser.parse_args()
    jobs = [(u, s, args.first_seed + i) for u in SETUPS for s in SCENARIOS for i in range(args.seeds)]
    with Pool(10) as pool:
        rows = pool.map(row_only, jobs, chunksize=1)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    outcomes = ["success", "collision", "timeout", "false_arrival"]
    for title, group in (("static layouts", SCENARIOS[:6]), ("moving obstacles", MOVING)):
        print(f"\n{title}\n{'setup':16s}" + "".join(f"{o:>15s}" for o in outcomes))
        for u in SETUPS:
            mine = [r for r in rows if r["setup"] == u and r["scenario"] in group]
            print(f"{u:16s}" + "".join(f"{100 * sum(r['outcome'] == o for r in mine) / len(mine):14.0f}%" for o in outcomes))
    print("\nsuccess by scenario (out of %d)" % args.seeds)
    for s in SCENARIOS:
        print(f"{s:16s}" + " ".join(f"{u}={sum(r['outcome'] == 'success' for r in rows if r['setup'] == u and r['scenario'] == s):2d}"
                                    for u in SETUPS))
