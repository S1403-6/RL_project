from demos.common import parse_args
from sim.world import World
from sim.robot import Robot
from obstacles.static import StaticObstacles
from sensors.camera import Camera

args = parse_args()
world = World(gui=not args.headless)
robot = Robot(world, pose=(-4.0, -1.5, 0.0))
StaticObstacles().spawn(world)
world.step(120)
width, height, rgba = Camera(robot).read()
red = sum(1 for i in range(0, width * height * 4, 4)
          if rgba[i] > 90 and rgba[i + 1] < 60 and rgba[i + 2] < 60)
print(f"image {width}x{height}, obstacle (red) pixels: {red}")
world.close()
