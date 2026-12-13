"""Visit waypoints among obstacles, steering by odometry alone or by the EKF.

    ../../.venv/bin/python -m demos.ekf_demo          # runs both, saves results/ekf_runs.json
    python3 demos/ekf_video.py                        # makes results/ekf_compare.mp4

The controller (CBF on Lyapunov) gets only sensor data: the pose estimate and obstacles
tracked from the lidar. The true pose is recorded for scoring only.
"""
import json
import math
import os
import config as cfg
from sim.world import World
from sim.robot import Robot
from sensors.encoder import WheelEncoder
from sensors.imu import IMU
from sensors.lidar import Lidar
from localization.odometry import Odometry
from localization.ekf import EKFLocalizer
from obstacles.static import StaticObstacles
from perception import LidarObstacleTracker
from controllers.cbf_escape import CBFEscape
from controllers.base import Observation

WAYPOINTS = [(4, 3), (4, -3), (-4, 3), (-4, -3), (4, 3), (4, -3), (-4, -3)]
MAX_TIME = 240.0


def run(use_ekf, seed):
    world = World(gui=False)
    robot = Robot(world)
    obstacles = StaticObstacles()
    obstacles.spawn(world)
    world.step(120)
    encoder, imu, lidar = WheelEncoder(robot), IMU(robot, seed=seed), Lidar(robot, seed=seed)
    localizer = (EKFLocalizer if use_ekf else Odometry)(start=robot.true_pose())
    tracker, controller = LidarObstacleTracker(), CBFEscape()
    controller.reset()
    pose, scan, target = robot.true_pose(), lidar.read(), 0
    frames, arrivals, outcome = [], [], "timeout"
    for step in range(int(MAX_TIME / cfg.CONTROL_DT)):
        seen = tracker.update(scan, pose, cfg.CONTROL_DT)
        v, w = controller.act(Observation(pose, WAYPOINTS[target], scan, seen))
        robot.drive(v, w)
        world.step()
        scan = lidar.read()
        readings = dict(encoder=encoder.read(), gyro=imu.read()["gyro"][2])
        if use_ekf:
            readings["scan"] = scan
        pose = localizer.update(cfg.CONTROL_DT, **readings)
        true = robot.true_pose()
        frames.append([round(a, 3) for a in (*true, *pose)] + [target])
        if any(world.touching(robot.body, b) for b in obstacles.ids):
            outcome = "collision"
            break
        if math.dist(pose[:2], WAYPOINTS[target]) < cfg.GOAL_TOLERANCE:
            arrivals.append(round(math.dist(true[:2], WAYPOINTS[target]), 3))
            target += 1
            if target == len(WAYPOINTS):
                outcome = "finished"
                break
    world.close()
    errors = [math.dist(f[0:2], f[3:5]) for f in frames]
    return {"frames": frames, "arrivals": arrivals, "outcome": outcome, "time": len(frames) * cfg.CONTROL_DT,
            "mean_error": sum(errors) / len(errors), "max_error": max(errors)}


if __name__ == "__main__":
    out = {}
    for seed in range(5):
        for name, use_ekf in (("odometry", False), ("ekf", True)):
            r = run(use_ekf, seed)
            print(f"seed {seed} {name:8s} {r['outcome']:9s} {r['time']:6.1f}s waypoints {len(r['arrivals'])}/{len(WAYPOINTS)} "
                  f"pos error mean {r['mean_error']:.3f} max {r['max_error']:.3f}  true miss at waypoints {r['arrivals']}")
            if seed == 0:
                out[name] = r
    out["waypoints"] = WAYPOINTS
    out["obstacles"] = [[x, y, 0.25] for x, y in StaticObstacles().positions]
    os.makedirs("results", exist_ok=True)
    with open("results/ekf_runs.json", "w") as f:
        json.dump(out, f)
