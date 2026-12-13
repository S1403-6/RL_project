import math
import pybullet as p
from sensors.base import Sensor


class WheelEncoder(Sensor):
    """Returns (left_ticks, right_ticks) turned since the previous read."""

    def __init__(self, robot, ticks_per_rev=1024):
        super().__init__(robot)
        self.ticks_per_rev = ticks_per_rev
        self.previous = self._counts()

    def _counts(self):
        return [math.floor(p.getJointState(self.robot.body, j, physicsClientId=self.client)[0]
                           / (2 * math.pi) * self.ticks_per_rev)
                for j in (self.robot.left, self.robot.right)]

    def read(self):
        now = self._counts()
        delta = (now[0] - self.previous[0], now[1] - self.previous[1])
        self.previous = now
        return delta
