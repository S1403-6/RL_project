"""Maths shared by the controllers."""
import math
import config as cfg

ROBOT_R = 0.26      # circle around the robot
MARGIN = 0.08       # extra safety distance
LOOK = 0.12         # look-ahead point, so that w can steer it sideways


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def goal_polar(obs):
    """(distance, heading error) to the goal."""
    x, y, yaw = obs.pose
    dx, dy = obs.goal[0] - x, obs.goal[1] - y
    return math.hypot(dx, dy), wrap(math.atan2(dy, dx) - yaw)


def arrived(obs):
    return goal_polar(obs)[0] < cfg.GOAL_TOLERANCE


def lookahead(pose):
    x, y, yaw = pose
    return x + LOOK * math.cos(yaw), y + LOOK * math.sin(yaw)


def to_vw(pose, ux, uy):
    """World velocity of the look-ahead point -> (v, w)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    v, w = ux * c + uy * s, (-ux * s + uy * c) / LOOK
    return clamp(v, -0.2, cfg.MAX_V), clamp(w, -cfg.MAX_W, cfg.MAX_W)


def preferred_velocity(obs, point):
    dx, dy = obs.goal[0] - point[0], obs.goal[1] - point[1]
    d = math.hypot(dx, dy) or 1e-9
    speed = min(cfg.MAX_V, d)
    return speed * dx / d, speed * dy / d


def clearance(x, y, obstacles, t=0.0):
    """Gap between the robot circle and the nearest obstacle/wall at time t."""
    best = min(cfg.ARENA_HALF_X - abs(x), cfg.ARENA_HALF_Y - abs(y)) - 0.05 - ROBOT_R
    for ox, oy, vx, vy, r in obstacles:
        best = min(best, math.hypot(x - ox - vx * t, y - oy - vy * t) - r - ROBOT_R)
    return best


def unicycle(pose, v, w, dt):
    x, y, yaw = pose
    mid = yaw + w * dt / 2
    return x + v * math.cos(mid) * dt, y + v * math.sin(mid) * dt, yaw + w * dt


def solve_qp2(target, constraints, weights=(1.0, 1.0)):
    """min sum w_i (u_i - target_i)^2  s.t.  a.u >= b for (ax, ay, b).

    Exact for two variables: the optimum is the target, a projection onto one
    constraint line, or the corner of two lines. Returns None if infeasible.
    """
    sx, sy = math.sqrt(weights[0]), math.sqrt(weights[1])
    t = (target[0] * sx, target[1] * sy)
    cons = []
    for ax, ay, b in constraints:
        ax, ay = ax / sx, ay / sy
        n = math.hypot(ax, ay)
        if n > 1e-9:
            cons.append((ax / n, ay / n, b / n))
        elif b > 1e-9:
            return None

    def feasible(p):
        return all(ax * p[0] + ay * p[1] >= b - 1e-7 for ax, ay, b in cons)

    if feasible(t):
        return target
    best, best_cost = None, float("inf")

    def consider(p):
        nonlocal best, best_cost
        cost = (p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2
        if cost < best_cost and feasible(p):
            best, best_cost = p, cost

    for i, (ax, ay, b) in enumerate(cons):
        k = b - (ax * t[0] + ay * t[1])
        consider((t[0] + k * ax, t[1] + k * ay))
        for cx, cy, d in cons[i + 1:]:
            det = ax * cy - ay * cx
            if abs(det) > 1e-9:
                consider(((b * cy - ay * d) / det, (ax * d - b * cx) / det))
    return None if best is None else (best[0] / sx, best[1] / sy)
