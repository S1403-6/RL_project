"""Generate imitation-learning data: a controller drives, we log inputs and commands.

    python -m data.generate                       # defaults
    python -m data.generate --controllers dwa mppi --scenarios static mixed \
                            --sensors lidar camera --episodes 50
    python -m data.generate --controllers cbf --scenarios mixed --episodes 1 --gui

One file per episode: <out>/<sensors>/<controller>/<scenario>_<seed>.jsonl.gz
plus one line per episode in <out>/manifest.csv. See data/README.md.
"""
import argparse
import csv
import gzip
import json
import math
import os
import time
from multiprocessing import Pool
import pybullet as p
import config as cfg
from sim.world import World
from sim.robot import Robot
from localization.odometry import Odometry
from controllers import CONTROLLERS, make
from controllers.base import Observation
from perception import LidarObstacleTracker
from controllers.common import clamp, wrap, clearance
from data.scenarios import SCENARIOS, build, set_arena
from data.sensor_setups import SETUPS, SensorSuite

DEFAULT_CONTROLLERS = ["cbf", "orca", "dwa", "mpc", "mppi", "vfh"]
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "datasets")


def collided(world, robot):
    """Touching anything other than the floor (body 0)."""
    return any(c[2] != 0 for c in p.getContactPoints(bodyA=robot.body, physicsClientId=world.client))


def episode(job):
    controller_name, scenario, setup, seed, out, max_time, gui = job[:7]
    sensor_only = len(job) > 7 and job[7]      # controller sees obstacles only through the lidar
    # max_time None: random arena size with a matching time limit
    limit = set_arena(scenario, seed) if max_time is None else set_arena()
    max_time = limit if max_time is None else max_time
    start, goal, obstacle_sets = build(scenario, seed)
    world = World(gui=gui)
    world.mark_points(start, goal)
    robot = Robot(world, pose=start)
    for s in obstacle_sets:
        s.spawn(world)
    world.step(120)
    # segmentation classes: 0 floor/background, 1 wall, 2 static obstacle, 3 moving obstacle
    classes = {body: 1 for body in range(1, 5)}
    kinds = []
    for s in obstacle_sets:
        kind = "moving" if hasattr(s, "items") else "static"
        classes.update({body: 3 if kind == "moving" else 2 for body in s.ids})
        kinds += [kind] * len(s.ids)
    initial = [list(o) for s in obstacle_sets for o in s.states()]
    # outline of each obstacle (centre = x, y; radius above is the bounding circle)
    outlines = []
    for s in obstacle_sets:
        if s.shapes:
            outlines += s.shapes
        elif hasattr(s, "items"):
            outlines += [{"shape": "circle", "size": [r], "yaw": 0.0} for r in s.radii]
        else:
            outlines += [{"shape": "square", "size": [h], "yaw": 0.0} for h in s.sizes]
    sensors = SensorSuite(robot, setup, seed, classes)
    odom = Odometry(start=robot.true_pose())
    pose = (odom.x, odom.y, odom.yaw)
    controller = make(controller_name)
    tracker = LidarObstacleTracker() if sensor_only else None
    controller.reset()
    if hasattr(controller, "bind"):               # human drivers need the live window
        controller.bind(world, goal, start)
    previous, outcome, rows = (0.0, 0.0), "timeout", []

    raw = sensors.read()
    for step in range(int(max_time / cfg.CONTROL_DT)):
        states = [o for s in obstacle_sets for o in s.states()]
        seen = tracker.update(raw["lidar"], pose, cfg.CONTROL_DT) if sensor_only else states
        observation = Observation(pose, goal, raw["lidar"], seen)
        began = time.perf_counter()
        v, w = controller.act(observation)
        compute_ms = 1000 * (time.perf_counter() - began)
        v, w = clamp(v, -cfg.MAX_V, cfg.MAX_V), clamp(w, -cfg.MAX_W, cfg.MAX_W)
        dx, dy = goal[0] - pose[0], goal[1] - pose[1]
        true = robot.true_pose()
        linear, angular = p.getBaseVelocity(robot.body, physicsClientId=world.client)
        wheels = [p.getJointState(robot.body, j, physicsClientId=world.client)[:2]
                  for j in (robot.left, robot.right)]
        goal_distance = math.dist(true[:2], goal)
        rows.append({
            "t": round(step * cfg.CONTROL_DT, 3),
            "input": {"goal": [round(math.hypot(dx, dy), 3), round(wrap(math.atan2(dy, dx) - pose[2]), 4)],
                      "prev_action": [round(a, 4) for a in previous],
                      "odom_pose": [round(a, 4) for a in pose],
                      **sensors.record(raw)},
            "output": {"v": round(v, 4), "w": round(w, 4),
                       "dv": round((v - previous[0]) / cfg.CONTROL_DT, 3),
                       "dw": round((w - previous[1]) / cfg.CONTROL_DT, 3)},
            # not available to a real robot: for evaluation only, never train on it
            "truth": {"pose": [round(a, 4) for a in true],
                      "velocity": [round(a, 4) for a in (linear[0], linear[1], angular[2])],
                      "wheels": [[round(a, 4) for a in wheel] for wheel in wheels],
                      "goal_distance": round(goal_distance, 4),
                      "clearance": round(clearance(true[0], true[1], states), 4),
                      "obstacles": [[round(a, 3) for a in o] for o in states]},
            "compute_ms": round(compute_ms, 3),
            # what the controller decided from, if it exposes it (used to replay the same inputs)
            **({"policy_input": controller.features} if getattr(controller, "features", None) else {}),
            **({"estimate": [[round(a, 3) for a in o] for o in seen]} if sensor_only else {}),
        })
        previous = (v, w)
        robot.drive(v, w)
        for s in obstacle_sets:
            s.update(cfg.CONTROL_DT)
        world.step()
        raw = sensors.read()
        pose = odom.update(cfg.CONTROL_DT, encoder=raw["encoder"], gyro=raw["imu"]["gyro"][2])
        hit = collided(world, robot)
        reached = not hit and math.dist(pose[:2], goal) < cfg.GOAL_TOLERANCE
        after = robot.true_pose()
        states_after = [o for s in obstacle_sets for o in s.states()]
        rows[-1]["transition"] = {
            "progress": round(goal_distance - math.dist(after[:2], goal), 5),
            "clearance": round(clearance(after[0], after[1], states_after), 4),
            "collision": hit, "success": reached, "done": hit or reached}
        if hit or reached:
            outcome = "collision" if hit else "success"
            break

    if rows:      # observation after the last action (next_obs for GAIL / AIRL)
        dx, dy = goal[0] - pose[0], goal[1] - pose[1]
        rows[-1]["next_input"] = {
            "goal": [round(math.hypot(dx, dy), 3), round(wrap(math.atan2(dy, dx) - pose[2]), 4)],
            "prev_action": [round(a, 4) for a in previous],
            "odom_pose": [round(a, 4) for a in pose], **sensors.record(raw)}
        rows[-1]["transition"]["done"] = True
        rows[-1]["transition"]["timeout"] = outcome == "timeout"
    final_error = math.dist(robot.true_pose()[:2], goal)
    world.close()
    folder = os.path.join(out, setup, controller_name)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{scenario}_{seed:04d}.jsonl.gz")
    meta = {"controller": controller_name, "scenario": scenario, "seed": seed, "sensors": setup,
            "expert_input": "sensors" if sensor_only else "privileged",
            "outcome": outcome, "steps": len(rows), "start": start, "goal": goal, "dt": cfg.CONTROL_DT, "time_limit_s": max_time,
            "arena_half_size": [cfg.ARENA_HALF_X, cfg.ARENA_HALF_Y],
            "robot": {"wheel_radius": cfg.WHEEL_RADIUS, "wheel_base": cfg.WHEEL_BASE,
                      "max_v": cfg.MAX_V, "max_w": cfg.MAX_W},
            "lidar_angles_rad": [round(a, 5) for a in sensors.lidar.angles],
            "obstacles": [{"type": k, "x": o[0], "y": o[1], "vx": o[2], "vy": o[3], "radius": o[4], **sp}
                          for k, o, sp in zip(kinds, initial, outlines)]}
    with open(path.replace(".jsonl.gz", ".meta.json"), "w") as f:
        json.dump(meta, f)
    with gzip.open(path, "wt") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return {"file": os.path.relpath(path, out), "sensors": setup, "controller": controller_name,
            "scenario": scenario, "seed": seed, "outcome": outcome, "steps": len(rows),
            "true_goal_error_m": round(final_error, 3),
            "start": " ".join(f"{a:.3f}" for a in start), "goal": " ".join(f"{a:.3f}" for a in goal)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controllers", nargs="+", default=DEFAULT_CONTROLLERS, choices=list(CONTROLLERS))
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--sensors", nargs="+", default=["all"], choices=list(SETUPS))
    parser.add_argument("--episodes", type=int, default=20, help="per combination")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--max-time", type=float, default=60.0)
    parser.add_argument("--varied", action="store_true", help="random arena size and time limit")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--gui", action="store_true", help="watch (runs one episode at a time)")
    args = parser.parse_args()

    jobs = [(c, s, k, seed, args.out, None if args.varied else args.max_time, args.gui)
            for k in args.sensors for c in args.controllers for s in args.scenarios
            for seed in range(args.first_seed, args.first_seed + args.episodes)]
    os.makedirs(args.out, exist_ok=True)
    manifest = os.path.join(args.out, "manifest.csv")
    new = not os.path.exists(manifest)
    print(f"{len(jobs)} episodes -> {args.out}")
    with open(manifest, "a", newline="") as f:
        writer = None
        pool = None if args.gui else Pool(args.workers)
        results = map(episode, jobs) if args.gui else pool.imap_unordered(episode, jobs)
        for i, row in enumerate(results, 1):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"[{i}/{len(jobs)}] {row['controller']:12s} {row['scenario']:13s} "
                  f"seed {row['seed']:3d}: {row['outcome']} ({row['steps']} steps)", flush=True)
        if pool:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
