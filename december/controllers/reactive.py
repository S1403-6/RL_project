"""Lidar-only controllers (VFH, follow-the-gap) and a potential field."""
import math
import config as cfg
from controllers.base import Controller
from controllers.common import (arrived, goal_polar, wrap, clamp, lookahead,
                                preferred_velocity, to_vw, ROBOT_R, MARGIN)


def free_directions(scan, look, inflate=ROBOT_R + MARGIN):
    hits = [(a, d) for a, d in scan if d < min(look + inflate, 7.9)]
    return [(a, all(abs(wrap(a - b)) >= math.asin(min(1.0, inflate / max(d, inflate)))
                    for b, d in hits)) for a, _ in scan]


def drive_towards(heading, scan):
    front = min((d for a, d in scan if abs(a) < 0.5), default=8.0)
    v = cfg.MAX_V * max(0.0, math.cos(heading)) * clamp((front - 0.3) / 0.8, 0.15, 1.0)
    return v, clamp(2.5 * heading, -cfg.MAX_W, cfg.MAX_W)


class VFH(Controller):
    """Vector field histogram (simplified): free direction closest to the goal."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = 0.0

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        rho, target = goal_polar(obs)
        free = [a for a, ok in free_directions(obs.scan, min(1.0, rho)) if ok]
        if not free:
            return 0.0, cfg.MAX_W / 2
        self.previous = min(free, key=lambda a: abs(wrap(a - target)) + 0.3 * abs(wrap(a - self.previous)))
        return drive_towards(self.previous, obs.scan)


class FollowTheGap(Controller):
    """Steer into a wide gap near the goal direction."""

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        rho, target = goal_polar(obs)
        gaps, current = [], []
        for a, ok in free_directions(obs.scan, min(1.2, rho)):
            if ok:
                current.append(a)
            elif current:
                gaps.append(current)
                current = []
        if current:
            gaps.append(current)
        if not gaps:
            return 0.0, cfg.MAX_W / 2

        def nearest(gap):
            return min(gap, key=lambda a: abs(wrap(a - target)))

        gap = min(gaps, key=lambda g: abs(wrap(nearest(g) - target)) - 0.02 * len(g))
        return drive_towards(nearest(gap), obs.scan)


class PotentialField(Controller):
    """Attraction to the goal, repulsion from obstacles and walls, small swirl."""

    def __init__(self, gain=0.12, reach=1.0, swirl=0.6):
        self.gain, self.reach, self.swirl = gain, reach, swirl

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        px, py = lookahead(obs.pose)
        ux, uy = preferred_velocity(obs, (px, py))
        sources = [(1, 0, px + cfg.ARENA_HALF_X - ROBOT_R), (-1, 0, cfg.ARENA_HALF_X - px - ROBOT_R),
                   (0, 1, py + cfg.ARENA_HALF_Y - ROBOT_R), (0, -1, cfg.ARENA_HALF_Y - py - ROBOT_R)]
        for ox, oy, _, _, r in obs.obstacles:
            d = math.hypot(px - ox, py - oy) or 1e-9
            sources.append(((px - ox) / d, (py - oy) / d, d - r - ROBOT_R))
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
