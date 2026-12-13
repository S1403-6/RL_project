"""Lidar-only controllers: no obstacle positions or velocities needed."""
import math
import config as cfg
from controllers.base import Controller
from controllers.common import (arrived, goal_polar, wrap, clamp, ROBOT_R, MARGIN, LIDAR_MAX)


def blocked_angles(scan, look, inflate=ROBOT_R + MARGIN):
    """For every beam direction: can the robot go `look` metres that way?"""
    hits = [(a, d) for a, d in scan if d < min(look + inflate, LIDAR_MAX - 0.1)]
    free = []
    for a, _ in scan:
        ok = all(not (abs(wrap(a - b)) < math.asin(min(1.0, inflate / max(d, inflate)))) for b, d in hits)
        free.append((a, ok))
    return free


def drive_towards(heading, front):
    w = clamp(2.5 * heading, -cfg.MAX_W, cfg.MAX_W)
    v = cfg.MAX_V * max(0.0, math.cos(heading)) * clamp((front - 0.3) / 0.8, 0.15, 1.0)
    return v, w


def front_distance(scan, half_angle=0.5):
    return min((d for a, d in scan if abs(a) < half_angle), default=LIDAR_MAX)


class VFH(Controller):
    """Vector field histogram (simplified): free direction closest to the goal."""

    def __init__(self, look=1.0):
        self.look = look
        self.reset()

    def reset(self):
        self.previous = 0.0

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        rho, target = goal_polar(obs)
        free = [a for a, ok in blocked_angles(obs.scan, min(self.look, rho)) if ok]
        if not free:
            return 0.0, cfg.MAX_W / 2
        best = min(free, key=lambda a: abs(wrap(a - target)) + 0.3 * abs(wrap(a - self.previous)))
        self.previous = best
        return drive_towards(best, front_distance(obs.scan))


class FollowTheGap(Controller):
    """Steer into the widest gap, biased towards the goal."""

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        rho, target = goal_polar(obs)
        free = blocked_angles(obs.scan, min(1.2, rho))
        gaps, current = [], []
        for a, ok in free:
            if ok:
                current.append(a)
            elif current:
                gaps.append(current)
                current = []
        if current:
            gaps.append(current)
        if not gaps:
            return 0.0, cfg.MAX_W / 2

        def score(gap):
            nearest = min(gap, key=lambda a: abs(wrap(a - target)))
            return abs(wrap(nearest - target)) - 0.02 * len(gap)

        gap = min(gaps, key=score)
        return drive_towards(min(gap, key=lambda a: abs(wrap(a - target))), front_distance(obs.scan))


class Bug(Controller):
    """Go to the goal; when blocked, follow the obstacle boundary until closer than before."""

    def reset(self):
        self.hit_distance = None

    def __init__(self):
        self.reset()

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        rho, target = goal_polar(obs)
        free = blocked_angles(obs.scan, min(0.7, rho))
        goal_free = min(free, key=lambda f: abs(wrap(f[0] - target)))[1]
        if self.hit_distance is None and not goal_free:
            self.hit_distance = rho
        elif self.hit_distance is not None and goal_free and rho < self.hit_distance - 0.2:
            self.hit_distance = None
        if self.hit_distance is None:
            return drive_towards(target, front_distance(obs.scan))
        # keep the obstacle on the right: first free direction turning left from it
        near_angle, near = min(obs.scan, key=lambda r: r[1])
        for i in range(len(obs.scan)):
            heading = wrap(near_angle + i * 2 * math.pi / len(obs.scan))
            if min(free, key=lambda f: abs(wrap(f[0] - heading)))[1]:
                return drive_towards(heading, front_distance(obs.scan))
        return 0.0, cfg.MAX_W / 2


class Braitenberg(Controller):
    """Goal attraction plus a push away from whichever side the lidar sees closer."""

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        _, target = goal_polar(obs)
        push = 0.0
        for a, d in obs.scan:
            if abs(a) < 1.6 and d < 1.0:
                push -= math.copysign((1.0 - d) * math.cos(a), a)
        front = front_distance(obs.scan)
        w = clamp(1.5 * target + 0.6 * push, -cfg.MAX_W, cfg.MAX_W)
        return cfg.MAX_V * clamp((front - 0.35) / 0.8, 0.0, 1.0), w
