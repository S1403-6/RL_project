"""Drive in a straight line, watch it, and see every sensor's output.

    python -m demos.straight_demo            # window + printed readings
    python -m demos.straight_demo --record   # also save straight.mp4 (needs ffmpeg)
"""
import csv
import math
import sys
import pybullet as p
import config as cfg
from demos.common import parse_args
from sim.world import World
from sim.robot import Robot
from sensors.encoder import WheelEncoder
from sensors.imu import IMU
from sensors.lidar import Lidar
from sensors.camera import Camera
from localization.odometry import Odometry

record = "--record" in sys.argv
if record:
    sys.argv.remove("--record")
args = parse_args()

world = World(gui=not args.headless)
robot = Robot(world, pose=(-4.0, 0.0, 0.0))
world.step(240)  # settle
encoder, imu = WheelEncoder(robot), IMU(robot, seed=0)
lidar, camera = Lidar(robot, seed=0), Camera(robot)
odom = Odometry(start=robot.true_pose())

video = None
if record and world.gui:
    video = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, "straight.mp4")

ray_ids = [-1] * len(lidar.angles)


def draw_lidar(scan):
    x, y, yaw = robot.true_pose()
    z = cfg.WHEEL_RADIUS + lidar.height
    for i, (angle, dist) in enumerate(scan):
        end = [x + dist * math.cos(yaw + angle), y + dist * math.sin(yaw + angle), z]
        ray_ids[i] = p.addUserDebugLine([x, y, z], end, [0, 0.7, 0],
                                        replaceItemUniqueId=ray_ids[i])


log = open("straight_log.csv", "w", newline="")
writer = csv.writer(log)
writer.writerow(["t", "enc_left", "enc_right", "ax", "ay", "az", "wz",
                 "lidar_front", "lidar_left", "lidar_right", "lidar_back",
                 "est_x", "est_y", "true_x", "true_y"])

for step in range(1, 241):  # 12 seconds at 20 Hz
    robot.drive(0.5, 0.0)
    world.step()

    ticks = encoder.read()
    motion = imu.read()
    scan = lidar.read()
    pose = odom.update(cfg.CONTROL_DT, encoder=ticks, gyro=motion["gyro"][2])
    true = robot.true_pose()

    def beam(deg):
        return min(scan, key=lambda r: abs(math.atan2(math.sin(r[0] - math.radians(deg)),
                                                      math.cos(r[0] - math.radians(deg)))))[1]

    front, left, right, back = beam(0), beam(90), beam(-90), beam(180)
    t = step * cfg.CONTROL_DT
    writer.writerow([round(v, 4) for v in (t, *ticks, *motion["accel"], motion["gyro"][2],
                                           front, left, right, back, *pose[:2], *true[:2])])

    if world.gui:
        draw_lidar(scan)
        if step % 4 == 0:
            camera.read()  # refreshes the camera preview panels in the window

    if step % 20 == 0:
        ax, ay, az = motion["accel"]
        print(f"\n--- t = {t:.0f} s ---")
        print(f"encoder  ticks this step: left={ticks[0]} right={ticks[1]}")
        print(f"imu      accel=({ax:.2f}, {ay:.2f}, {az:.2f}) m/s^2  yaw rate={motion['gyro'][2]:.3f} rad/s")
        print(f"lidar    front={front:.2f} left={left:.2f} right={right:.2f} back={back:.2f} m")
        print(f"position estimated=({pose[0]:.2f}, {pose[1]:.2f})  true=({true[0]:.2f}, {true[1]:.2f})")
        if not world.gui or step % 80 == 0:
            w, h, _ = camera.read()
            print(f"camera   {w}x{h} image captured")

log.close()
print("\nall readings saved to straight_log.csv")
if video is not None:
    p.stopStateLogging(video)
    print("video saved to straight.mp4")
if world.gui:
    input("press Enter to close the window...")
world.close()
