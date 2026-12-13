import math
from demos.common import parse_args
from sim.world import World
from sim.robot import Robot
from obstacles.static import StaticObstacles
from sensors.lidar import Lidar

args = parse_args()
world = World(gui=not args.headless)
robot = Robot(world)
StaticObstacles().spawn(world)
world.step(120)
lidar = Lidar(robot, seed=0)
scan = lidar.read()
for angle, dist in scan[::9]:
    print(f"angle {math.degrees(angle):6.0f} deg  distance {dist:.2f} m")
nearest = min(scan, key=lambda r: r[1])
print(f"nearest: {nearest[1]:.2f} m at {math.degrees(nearest[0]):.0f} deg")
world.close()
