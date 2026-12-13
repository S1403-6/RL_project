"""Encoders + gyro: how far does the estimated pose drift from the truth?"""
import math
import config as cfg
from demos.common import parse_args
from sim.world import World
from sim.robot import Robot
from sensors.encoder import WheelEncoder
from sensors.imu import IMU
from localization.odometry import Odometry

args = parse_args()
world = World(gui=not args.headless)
robot = Robot(world, pose=(0.0, -1.0, 0.0))  # clear of walls
world.step(120)  # let it settle
encoder, imu = WheelEncoder(robot), IMU(robot, seed=0)
odom = Odometry(start=robot.true_pose())

for i in range(400):
    robot.drive(0.5, 0.5)
    world.step()
    est = odom.update(cfg.CONTROL_DT, encoder=encoder.read(), gyro=imu.read()["gyro"][2])
    if i % 80 == 79:
        true = robot.true_pose()
        err = math.hypot(est[0] - true[0], est[1] - true[1])
        print(f"t={(i + 1) * cfg.CONTROL_DT:4.1f}s  true=({true[0]:.2f},{true[1]:.2f})  "
              f"est=({est[0]:.2f},{est[1]:.2f})  error={err:.3f} m")
world.close()
