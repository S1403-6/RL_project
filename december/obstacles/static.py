import math
from obstacles.base import ObstacleSet
from obstacles import shapes

DEFAULT_LAYOUT = [(-2.0, -1.5), (-0.5, 0.5), (1.0, -1.0), (2.0, 1.5), (-2.5, 1.5), (0.5, 2.5)]


class StaticObstacles(ObstacleSet):
    def __init__(self, positions=DEFAULT_LAYOUT, half_size=0.25, shapes=None):
        """half_size: one number, or one per obstacle. shapes: optional specs from
        obstacles.shapes (one per obstacle); then half_size is ignored."""
        self.shapes = shapes
        self.positions = list(positions)
        self.sizes = (list(half_size) if isinstance(half_size, (list, tuple))
                      else [half_size] * len(self.positions))
        self.ids = []

    def spawn(self, world):
        if self.shapes:
            self.ids = [shapes.create(world, sp, q, [0.9, 0.1, 0.1, 1]) for sp, q in zip(self.shapes, self.positions)]
            return
        self.ids = [world.add_box([x, y, 0.25], [h, h, 0.25], [0.9, 0.1, 0.1, 1])
                    for (x, y), h in zip(self.positions, self.sizes)]

    def states(self):
        """[(x, y, vx, vy, radius)] with exact values."""
        if self.shapes:
            return [(x, y, 0.0, 0.0, shapes.bounding_radius(sp)) for (x, y), sp in zip(self.positions, self.shapes)]
        return [(x, y, 0.0, 0.0, h * math.sqrt(2)) for (x, y), h in zip(self.positions, self.sizes)]
