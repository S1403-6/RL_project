import math
import pybullet as p
import config as cfg
from obstacles.base import ObstacleSet
from obstacles import shapes


class MovingObstacles(ObstacleSet):
    """Round obstacles at constant velocity that bounce off walls and ignore the robot."""

    def __init__(self, items, radius=0.25, shapes=None):
        """items: [(x, y, vx, vy)]. shapes: optional specs from obstacles.shapes, one per
        obstacle; radius must then be each shape's bounding radius."""
        self.shapes = shapes
        self.items = [list(i) for i in items]
        # radius may be one number or one per obstacle
        self.radii = list(radius) if isinstance(radius, (list, tuple)) else [radius] * len(self.items)
        self.ids, self.client = [], None

    def spawn(self, world):
        self.client = c = world.client
        if self.shapes:
            self.ids = [shapes.create(world, sp, (x, y), [1, 0.4, 0, 1])
                        for sp, (x, y, _, _) in zip(self.shapes, self.items)]
            self.orientations = [p.getQuaternionFromEuler([0, 0, 0 if sp["shape"] in ("circle", "triangle") else sp["yaw"]])
                                 for sp in self.shapes]
            return
        for (x, y, _, _), r in zip(self.items, self.radii):
            vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=0.5,
                                      rgbaColor=[1, 0.4, 0, 1], physicsClientId=c)
            col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=0.5,
                                         physicsClientId=c)
            self.ids.append(p.createMultiBody(0, col, vis, [x, y, 0.25], physicsClientId=c))

    def update(self, dt):
        for item, r in zip(self.items, self.radii):
            for axis, size in ((0, cfg.ARENA_HALF_X), (1, cfg.ARENA_HALF_Y)):
                item[axis] += item[axis + 2] * dt
                limit = size - r - 0.05
                if abs(item[axis]) > limit:
                    item[axis] = math.copysign(limit, item[axis])
                    item[axis + 2] *= -1
        quats = getattr(self, "orientations", None) or [[0, 0, 0, 1]] * len(self.ids)
        for body, (x, y, _, _), q in zip(self.ids, self.items, quats):
            p.resetBasePositionAndOrientation(body, [x, y, 0.25], q, physicsClientId=self.client)

    def states(self):
        return [(x, y, vx, vy, r) for (x, y, vx, vy), r in zip(self.items, self.radii)]
