"""Physics client, floor, walls and start/goal markers."""
import time
import pybullet as p
import pybullet_data
import config as cfg


class World:
    def __init__(self, gui=True):
        self.gui = gui
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(cfg.SIM_DT, physicsClientId=self.client)
        p.loadURDF("plane.urdf", physicsClientId=self.client)
        self._walls()
        if gui:
            p.resetDebugVisualizerCamera(9, 0, -75, [0, 0, 0], physicsClientId=self.client)

    def add_box(self, pos, half, color, mass=0.0, solid=True):
        c = self.client
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color, physicsClientId=c)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=c) if solid else -1
        return p.createMultiBody(mass, col, vis, pos, physicsClientId=c)

    def _walls(self):
        x, y, grey = cfg.ARENA_HALF_X, cfg.ARENA_HALF_Y, [0.6, 0.6, 0.6, 1]
        for sign in (-1, 1):
            self.add_box([0, sign * y, 0.25], [x, 0.05, 0.25], grey)
            self.add_box([sign * x, 0, 0.25], [0.05, y, 0.25], grey)

    def mark_points(self, start=cfg.START, goal=cfg.GOAL):
        """Flat, non-solid markers (invisible to lidar)."""
        self.add_box([start[0], start[1], 0.005], [0.2, 0.2, 0.005], [1, 0.8, 0, 1], solid=False)
        self.add_box([goal[0], goal[1], 0.005], [0.2, 0.2, 0.005], [0, 0.8, 0, 1], solid=False)

    def step(self, n=cfg.SUBSTEPS):
        for _ in range(n):
            p.stepSimulation(physicsClientId=self.client)
        if self.gui:
            time.sleep(n * cfg.SIM_DT)

    def touching(self, a, b):
        return bool(p.getContactPoints(a, b, physicsClientId=self.client))

    def close(self):
        p.disconnect(self.client)
