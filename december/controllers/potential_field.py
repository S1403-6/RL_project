import math
from controllers.base import Controller
from controllers.common import (arrived, lookahead, preferred_velocity, to_vw, ROBOT_R, LOOK)
import config as cfg


class PotentialField(Controller):
    """Attraction to the goal, repulsion from obstacles and walls, small swirl."""

    def __init__(self, gain=0.12, reach=1.0, swirl=0.6):
        self.gain, self.reach, self.swirl = gain, reach, swirl

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        px, py = lookahead(obs.pose)
        ux, uy = preferred_velocity(obs, (px, py))
        sources = []
        for ox, oy, vx, vy, r in obs.obstacles:
            d = math.hypot(px - ox, py - oy)
            sources.append(((px - ox) / d, (py - oy) / d, d - r - ROBOT_R))
        sources += [(1, 0, px + cfg.ARENA_HALF_X - ROBOT_R), (-1, 0, cfg.ARENA_HALF_X - px - ROBOT_R),
                    (0, 1, py + cfg.ARENA_HALF_Y - ROBOT_R), (0, -1, cfg.ARENA_HALF_Y - py - ROBOT_R)]
        for nx, ny, gap in sources:
            if gap < self.reach:
                gap = max(gap, 0.05)
                f = self.gain * (1 / gap - 1 / self.reach) / gap ** 0.5
                ux += f * (nx - self.swirl * ny)
                uy += f * (ny + self.swirl * nx)
        n = math.hypot(ux, uy)
        if n > cfg.MAX_V:
            ux, uy = ux * cfg.MAX_V / n, uy * cfg.MAX_V / n
        return to_vw(obs.pose, ux, uy)
