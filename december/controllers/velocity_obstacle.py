"""VO, RVO, HRVO (sampled velocities) and ORCA (half-planes)."""
import math
import config as cfg
from controllers.base import Controller
from controllers.common import (arrived, lookahead, preferred_velocity, to_vw, solve_qp2,
                                ROBOT_R, MARGIN, LOOK)


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


class VO(Controller):
    def __init__(self, horizon=3.0):
        self.horizon = horizon
        self.reset()

    def reset(self):
        self.velocity = (0.0, 0.0)

    def apex(self, rel, right, left, vo):
        return vo

    def penalty(self, u, p, obstacles):
        """0 if velocity u is safe, larger the sooner it would collide."""
        worst = 0.0
        for ox, oy, vx, vy, r in obstacles:
            rel = (ox - p[0], oy - p[1])
            R = r + ROBOT_R + MARGIN + LOOK
            d = max(math.hypot(*rel), R + 1e-3)
            centre, half = math.atan2(rel[1], rel[0]), math.asin(R / d)
            right = (math.cos(centre - half), math.sin(centre - half))
            left = (math.cos(centre + half), math.sin(centre + half))
            apex = self.apex(rel, right, left, (vx, vy))
            q = (u[0] - apex[0], u[1] - apex[1])
            speed = math.hypot(*q)
            if speed > 1e-9 and cross(right, q) > 0 and cross(left, q) < 0:
                ttc = (d - R) / speed
                if q[0] * rel[0] + q[1] * rel[1] > 0 and ttc < self.horizon:
                    worst = max(worst, 1.0 / (ttc + 0.05))
        for axis, size in ((0, cfg.ARENA_HALF_X), (1, cfg.ARENA_HALF_Y)):
            if abs(p[axis] + u[axis]) > size - ROBOT_R - LOOK:
                worst = max(worst, 2.0)
        return worst

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        p = lookahead(obs.pose)
        pref = preferred_velocity(obs, p)
        samples = [pref, (0.0, 0.0)]
        for speed in (0.2, 0.4, 0.6, cfg.MAX_V):
            samples += [(speed * math.cos(k * math.pi / 18), speed * math.sin(k * math.pi / 18))
                        for k in range(36)]
        heading = (math.cos(obs.pose[2]), math.sin(obs.pose[2]))

        def cost(u):
            turning = 0.1 * (math.hypot(*u) - u[0] * heading[0] - u[1] * heading[1])
            return 3 * self.penalty(u, p, obs.obstacles) + math.dist(u, pref) + turning

        v, w = to_vw(obs.pose, *min(samples, key=cost))
        self.velocity = (v * heading[0], v * heading[1])
        return v, w


class RVO(VO):
    """Assumes the obstacle does half of the avoiding (ours do not)."""

    def apex(self, rel, right, left, vo):
        return ((self.velocity[0] + vo[0]) / 2, (self.velocity[1] + vo[1]) / 2)


class HRVO(VO):
    """RVO leg on the side being passed, full VO leg on the other."""

    def apex(self, rel, right, left, vo):
        rvo = ((self.velocity[0] + vo[0]) / 2, (self.velocity[1] + vo[1]) / 2)
        on_right = cross(rel, (self.velocity[0] - rvo[0], self.velocity[1] - rvo[1])) < 0
        (a, da), (b, db) = ((rvo, right), (vo, left)) if on_right else ((vo, right), (rvo, left))
        det = cross(da, db)
        if abs(det) < 1e-9:
            return rvo
        t = cross((b[0] - a[0], b[1] - a[1]), db) / det
        return (a[0] + t * da[0], a[1] + t * da[1])


class ORCA(Controller):
    """ORCA with this robot taking 100% of the responsibility."""

    def __init__(self, horizon=2.5):
        self.horizon = horizon
        self.reset()

    def reset(self):
        self.velocity = (0.0, 0.0)

    def half_plane(self, p, ob, dt):
        ox, oy, vx, vy, r = ob
        rx, ry = ox - p[0], oy - p[1]
        wx, wy = self.velocity[0] - vx, self.velocity[1] - vy
        R = r + ROBOT_R + MARGIN + LOOK
        d2 = rx * rx + ry * ry
        tau = self.horizon if d2 > R * R else dt * 4
        cx, cy = wx - rx / tau, wy - ry / tau
        clen = math.hypot(cx, cy) or 1e-9
        dot = cx * rx + cy * ry
        if d2 <= R * R or (dot < 0 and dot * dot > R * R * clen * clen):
            nx, ny = cx / clen, cy / clen            # exit through the cut-off circle
            ux, uy = (R / tau - clen) * nx, (R / tau - clen) * ny
        else:                                        # exit through a leg
            leg = math.sqrt(d2 - R * R)
            if rx * wy - ry * wx > 0:
                lx, ly = (rx * leg - ry * R) / d2, (rx * R + ry * leg) / d2
            else:
                lx, ly = -(rx * leg + ry * R) / d2, -(-rx * R + ry * leg) / d2
            k = wx * lx + wy * ly
            ux, uy = k * lx - wx, k * ly - wy
            nx, ny = -ly, lx
        return nx, ny, nx * (self.velocity[0] + ux) + ny * (self.velocity[1] + uy)

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        p = lookahead(obs.pose)
        pref = preferred_velocity(obs, p)
        pref = (pref[0] + 0.05 * pref[1], pref[1] - 0.05 * pref[0])   # symmetry breaker
        planes = [self.half_plane(p, ob, obs.dt) for ob in obs.obstacles if math.dist(p, ob[:2]) < 3.0]
        gap, m = ROBOT_R + LOOK, cfg.MAX_V
        walls = [(1, 0, -(p[0] + cfg.ARENA_HALF_X - gap)), (-1, 0, -(cfg.ARENA_HALF_X - p[0] - gap)),
                 (0, 1, -(p[1] + cfg.ARENA_HALF_Y - gap)), (0, -1, -(cfg.ARENA_HALF_Y - p[1] - gap))]
        box = [(1, 0, -m), (-1, 0, -m), (0, 1, -m), (0, -1, -m)]
        u = (0.0, 0.0)
        for slack in (0.0, 0.05, 0.15, 0.4, 1.0):    # relax if nothing satisfies all
            found = solve_qp2(pref, [(a, b, c - slack) for a, b, c in planes] + walls + box)
            if found is not None:
                u = found
                break
        v, w = to_vw(obs.pose, *u)
        self.velocity = (v * math.cos(obs.pose[2]), v * math.sin(obs.pose[2]))
        return v, w
