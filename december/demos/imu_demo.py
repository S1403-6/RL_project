"""Rest, speed up, then turn: watch the IMU readings change."""
from demos.common import parse_args
from sim.world import World
from sim.robot import Robot
from sensors.imu import IMU

args = parse_args()
world = World(gui=not args.headless)
robot = Robot(world, pose=(-3.0, 0.0, 0.0))
world.step(240)
imu = IMU(robot, seed=0)

for name, v, w in [("rest", 0.0, 0.0), ("speed up", 0.8, 0.0), ("turn left", 0.4, 1.0)]:
    samples = []
    for _ in range(20):  # 1 second
        robot.drive(v, w)
        world.step()
        samples.append(imu.read())
    ax, ay, az = (sum(s["accel"][i] for s in samples) / 20 for i in range(3))
    wz = sum(s["gyro"][2] for s in samples) / 20
    print(f"{name:10s} accel=({ax:5.2f}, {ay:5.2f}, {az:5.2f}) m/s^2  yaw rate={wz:5.2f} rad/s")
world.close()
