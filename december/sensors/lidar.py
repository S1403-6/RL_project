import math
import random
import pybullet as p
from sensors.base import Sensor


class Lidar(Sensor):
    """2D scan. read() -> list of (angle_in_robot_frame, distance)."""

    def __init__(self, robot, n_rays=72, max_range=8.0, noise_std=0.01,
                 height=0.17, min_range=0.25, seed=None):
        super().__init__(robot)
        self.max_range, self.min_range = max_range, min_range
        self.noise_std, self.height = noise_std, height
        self.angles = [-math.pi + 2 * math.pi * i / n_rays for i in range(n_rays)]
        self.rng = random.Random(seed)

    def read(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot.body, physicsClientId=self.client)
        yaw = p.getEulerFromQuaternion(orn)[2]
        z = pos[2] + self.height
        starts, ends = [], []
        for a in self.angles:
            c, s = math.cos(yaw + a), math.sin(yaw + a)
            starts.append([pos[0] + self.min_range * c, pos[1] + self.min_range * s, z])
            ends.append([pos[0] + self.max_range * c, pos[1] + self.max_range * s, z])
        scan = []
        for a, hit in zip(self.angles, p.rayTestBatch(starts, ends, physicsClientId=self.client)):
            d = self.max_range
            if hit[0] >= 0:
                d = self.min_range + hit[2] * (self.max_range - self.min_range)
                d += self.rng.gauss(0, self.noise_std)
            scan.append((a, d))
        return scan
