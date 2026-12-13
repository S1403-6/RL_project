import math
import config as cfg
from localization.base import Localizer


class Odometry(Localizer):
    """Dead reckoning: distance from encoders, heading from gyro if given."""

    def __init__(self, start=cfg.START, ticks_per_rev=1024):
        self.x, self.y, self.yaw = start
        self.metres_per_tick = 2 * math.pi * cfg.WHEEL_RADIUS / ticks_per_rev

    def update(self, dt, encoder, gyro=None):
        left, right = (t * self.metres_per_tick for t in encoder)
        distance = (left + right) / 2
        turn = gyro * dt if gyro is not None else (right - left) / cfg.WHEEL_BASE
        self.x += distance * math.cos(self.yaw + turn / 2)
        self.y += distance * math.sin(self.yaw + turn / 2)
        self.yaw = math.atan2(math.sin(self.yaw + turn), math.cos(self.yaw + turn))
        return self.x, self.y, self.yaw
