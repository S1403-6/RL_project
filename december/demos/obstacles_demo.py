from demos.common import parse_args
from sim.world import World
from sim.robot import Robot
from obstacles.static import StaticObstacles

args = parse_args()
world = World(gui=not args.headless)
world.mark_points()
Robot(world)
obstacles = StaticObstacles()
obstacles.spawn(world)
for _ in range(200):
    world.step()
print(f"spawned {len(obstacles.ids)} static obstacles")
world.close()
