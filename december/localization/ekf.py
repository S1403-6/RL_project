"""Extended Kalman filter: encoders + gyro to predict, lidar against the arena walls to correct.

Uses sensor data and the known arena size only. Pure Python (the venv has no numpy).
"""
import math
import config as cfg
from localization.odometry import Odometry

# wall faces the lidar sees: walls are 0.1 m thick, centred on the arena edge
WALL_X = cfg.ARENA_HALF_X - 0.05
WALL_Y = cfg.ARENA_HALF_Y - 0.05

BEAM_STD = 0.05      # trust in one beam (more than its 1 cm noise: beams are not independent)
GATE = 0.25          # a beam this far from the expected wall distance is probably an obstacle
MAX_RANGE = 8.0


def expected_range(x, y, angle):
    """Distance to the walls along a world direction, and its gradient (d/dx, d/dy, d/dyaw)."""
    c, s = math.cos(angle), math.sin(angle)
    best, grad = float("inf"), None
    if abs(c) > 1e-6:
        h = (math.copysign(WALL_X, c) - x) / c
        best, grad = h, (-1 / c, 0.0, h * s / c)
    if abs(s) > 1e-6:
        h = (math.copysign(WALL_Y, s) - y) / s
        if h < best:
            best, grad = h, (0.0, -1 / s, -h * c / s)
    return best, grad


class EKFLocalizer(Odometry):
    """update(dt, encoder, gyro, scan) -> (x, y, yaw)."""

    def __init__(self, start=cfg.START, ticks_per_rev=1024):
        super().__init__(start, ticks_per_rev)
        self.P = [[1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 0.0, 1e-4]]
        self.used = 0

    def update(self, dt, encoder, gyro=None, scan=()):
        x0, y0, yaw0 = self.x, self.y, self.yaw
        super().update(dt, encoder, gyro)
        self._predict(self.x - x0, self.y - y0, math.atan2(math.sin(self.yaw - yaw0),
                                                           math.cos(self.yaw - yaw0)))
        self.used = 0
        for angle, dist in scan:
            self._correct(angle, dist)
        return self.x, self.y, self.yaw

    def _predict(self, dx, dy, turn):
        """P = F P F' + Q, the uncertainty grows with the distance moved and turned."""
        P = self.P
        F = [[1.0, 0.0, -dy], [0.0, 1.0, dx], [0.0, 0.0, 1.0]]
        FP = [[sum(F[i][k] * P[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        self.P = [[sum(FP[i][k] * F[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
        moved = math.hypot(dx, dy)
        q_pos = (0.2 * moved) ** 2 + 1e-6
        q_yaw = (0.1 * turn) ** 2 + 4e-6
        self.P[0][0] += q_pos
        self.P[1][1] += q_pos
        self.P[2][2] += q_yaw

    def _correct(self, angle, dist):
        """One scalar Kalman update for one beam."""
        if dist >= MAX_RANGE - 0.15:
            return
        expected, H = expected_range(self.x, self.y, self.yaw + angle)
        if H is None:
            return
        error = dist - expected
        if abs(error) > GATE:
            return
        P = self.P
        PH = [sum(P[i][k] * H[k] for k in range(3)) for i in range(3)]
        S = sum(H[i] * PH[i] for i in range(3)) + BEAM_STD ** 2
        K = [v / S for v in PH]
        self.x += K[0] * error
        self.y += K[1] * error
        self.yaw = math.atan2(math.sin(self.yaw + K[2] * error), math.cos(self.yaw + K[2] * error))
        self.P = [[P[i][j] - K[i] * PH[j] for j in range(3)] for i in range(3)]
        self.used += 1
