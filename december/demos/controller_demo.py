"""Watch any controller in PyBullet, steering by the odometry estimate.

    python -m demos.controller_demo --controller dwa --obstacles dynamic
    (obstacles: none, static, dynamic)
"""
import argparse
import math
import config as cfg
from sim.world import World
from sim.robot import Robot
from sensors.encoder import WheelEncoder
from sensors.imu import IMU
from sensors.lidar import Lidar
from localization.odometry import Odometry
from obstacles.static import StaticObstacles
from obstacles.dynamic import MovingObstacles
from controllers import CONTROLLERS, make
from controllers.base import Observation

parser = argparse.ArgumentParser()
parser.add_argument("--controller", default="dwa", choices=list(CONTROLLERS))
parser.add_argument("--obstacles", default="static", choices=["none", "static", "dynamic"])
parser.add_argument("--headless", action="store_true")
args = parser.parse_args()

world = World(gui=not args.headless)
world.mark_points()
robot = Robot(world)
obstacles = {"none": None, "static": StaticObstacles(), "dynamic": MovingObstacles()}[args.obstacles]
if obstacles:
    obstacles.spawn(world)
world.step(120)
encoder, imu, lidar = WheelEncoder(robot), IMU(robot, seed=0), Lidar(robot, seed=0)
odom = Odometry(start=robot.true_pose())
controller = make(args.controller)
pose, outcome = robot.true_pose(), "timeout"

for i in range(int(60 / cfg.CONTROL_DT)):
    states = obstacles.states() if obstacles else []
    v, w = controller.act(Observation(pose, cfg.GOAL, lidar.read(), states))
    robot.drive(v, w)
    if obstacles:
        obstacles.update(cfg.CONTROL_DT)
    world.step()
    pose = odom.update(cfg.CONTROL_DT, encoder=encoder.read(), gyro=imu.read()["gyro"][2])
    if obstacles and any(world.touching(robot.body, b) for b in obstacles.ids):
        outcome = "collision"
        break
    if math.dist(pose[:2], cfg.GOAL) < cfg.GOAL_TOLERANCE:
        outcome = "reached goal (by its own estimate)"
        break

true = robot.true_pose()
print(f"{args.controller}: {outcome} after {(i + 1) * cfg.CONTROL_DT:.1f}s, "
      f"true distance to goal {math.dist(true[:2], cfg.GOAL):.2f} m")
world.close()
