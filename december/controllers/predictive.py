"""Linear MPC, safe-corridor MPC, nonlinear MPC and MPPI."""
import math
import random
import config as cfg
from controllers.base import Controller
from controllers.common import (arrived, lookahead, to_vw, clearance, unicycle, clamp, wrap,
                                ROBOT_R, MARGIN, LOOK)


class LinearMPC(Controller):
    """Look-ahead point as a linear model p[k+1] = p[k] + u[k] h. Obstacles become
    one half-plane per step, solved by gradient descent with a penalty."""

    def __init__(self, steps=15, step=0.2, iterations=25):
        self.n, self.h, self.iterations = steps, step, iterations
        self.reset()

    def reset(self):
        self.u = [(0.0, 0.0)] * self.n

    def rollout(self, p):
        out = []
        for ux, uy in self.u:
            p = (p[0] + ux * self.h, p[1] + uy * self.h)
            out.append(p)
        return out

    def planes(self, obs, path):
        """Per step, a list of (nx, ny, b) meaning n.p >= b."""
        gap = ROBOT_R + LOOK
        walls = [(1, 0, -cfg.ARENA_HALF_X + gap), (-1, 0, -cfg.ARENA_HALF_X + gap),
                 (0, 1, -cfg.ARENA_HALF_Y + gap), (0, -1, -cfg.ARENA_HALF_Y + gap)]
        out = []
        for k, p in enumerate(path):
            t = (k + 1) * self.h
            step_planes = list(walls)
            for ox, oy, vx, vy, r in obs.obstacles:
                cx, cy = ox + vx * t, oy + vy * t
                dx, dy = p[0] - cx, p[1] - cy
                d = math.hypot(dx, dy)
                R = r + ROBOT_R + MARGIN + LOOK
                if d < R + 0.8:
                    nx, ny = (dx / d, dy / d) if d > 1e-6 else (1.0, 0.0)
                    nx, ny = nx - 0.25 * ny, ny + 0.25 * nx      # prefer passing one side
                    m = math.hypot(nx, ny)
                    step_planes.append((nx / m, ny / m, (nx * cx + ny * cy) / m + R))
            out.append(step_planes)
        return out

    def optimise(self, p0, goal, planes):
        for _ in range(self.iterations):
            grad = []
            for k, p in enumerate(self.rollout(p0)):
                weight = 3.0 if k == self.n - 1 else 0.15
                d = max(math.dist(p, goal), 1)
                gx, gy = weight * (p[0] - goal[0]) / d, weight * (p[1] - goal[1]) / d
                for nx, ny, b in planes[k]:
                    violation = b - nx * p[0] - ny * p[1]
                    if violation > 0:
                        gx -= 30 * violation * nx
                        gy -= 30 * violation * ny
                grad.append((gx, gy))
            sx = sy = 0.0
            for k in range(self.n - 1, -1, -1):          # u[k] moves every later point
                sx, sy = sx + grad[k][0], sy + grad[k][1]
                ux, uy = self.u[k]
                ux -= 0.12 * (sx * self.h + 0.02 * ux)
                uy -= 0.12 * (sy * self.h + 0.02 * uy)
                m = math.hypot(ux, uy)
                if m > cfg.MAX_V:
                    ux, uy = ux * cfg.MAX_V / m, uy * cfg.MAX_V / m
                self.u[k] = (ux, uy)

    def target(self, obs):
        return obs.goal

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        p = lookahead(obs.pose)
        self.optimise(p, self.target(obs), self.planes(obs, self.rollout(p)))
        return to_vw(obs.pose, *self.u[0])


class SFCMPC(LinearMPC):
    """Convex free polygon built from lidar points, then MPC inside it.
    Meant for static obstacles; it ignores obstacle velocities."""

    def planes(self, obs, path):
        x, y, yaw = obs.pose
        p = lookahead(obs.pose)
        polygon = []
        for _, qx, qy in sorted((d, x + d * math.cos(yaw + a), y + d * math.sin(yaw + a))
                                for a, d in obs.scan if d < 3.0):
            if any(nx * qx + ny * qy < b for nx, ny, b in polygon):
                continue                                   # already cut away
            dx, dy = p[0] - qx, p[1] - qy
            d = math.hypot(dx, dy) or 1e-9
            polygon.append((dx / d, dy / d, (dx * qx + dy * qy) / d + ROBOT_R + 0.05))
        return [polygon] * self.n

    def target(self, obs):
        """Reachable visible point closest to the goal."""
        x, y, yaw = obs.pose
        far = math.dist((x, y), obs.goal)
        options = []
        for a, _ in obs.scan:
            near = min(e for b, e in obs.scan if abs(wrap(b - a)) < 0.35)
            reach = min(near - ROBOT_R - 0.1, 1.5, far)
            if reach > 0.3:
                c = (x + reach * math.cos(yaw + a), y + reach * math.sin(yaw + a))
                options.append((math.dist(c, obs.goal) + 0.1 * abs(a), c))
        return min(options)[1] if options else obs.goal


def trajectory_cost(pose, controls, obs, step):
    cost, last_w = 0.0, 0.0
    for k, (v, w) in enumerate(controls):
        pose = unicycle(pose, v, w, step)
        t = (k + 1) * step
        gap = clearance(pose[0], pose[1], obs.obstacles, t)
        if gap < MARGIN + 0.1:
            cost += 400 * (MARGIN + 0.1 - gap) ** 2 + (50 / (1 + t) if gap < 0 else 0)
        cost += 0.15 * math.dist(pose[:2], obs.goal) + 0.01 * w * w + 0.02 * (w - last_w) ** 2
        last_w = w
    heading = abs(wrap(math.atan2(obs.goal[1] - pose[1], obs.goal[0] - pose[0]) - pose[2]))
    return cost + 3 * math.dist(pose[:2], obs.goal) + 0.3 * heading


class NMPC(Controller):
    """Nonlinear MPC on the unicycle model: finite-difference gradient descent
    from a few initial guesses."""

    def __init__(self, blocks=5, repeat=3, step=0.15, iterations=6):
        self.blocks, self.repeat, self.h, self.iterations = blocks, repeat, step, iterations
        self.reset()

    def reset(self):
        self.z = [cfg.MAX_V / 2, 0.0] * self.blocks

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0

        def f(z):
            controls = [(z[2 * b], z[2 * b + 1]) for b in range(self.blocks) for _ in range(self.repeat)]
            return trajectory_cost(obs.pose, controls, obs, self.h)

        def project(z):
            return [clamp(a, 0.0, cfg.MAX_V) if i % 2 == 0 else clamp(a, -cfg.MAX_W, cfg.MAX_W)
                    for i, a in enumerate(z)]

        z = min([self.z, [0.5, 1.2] * self.blocks, [0.5, -1.2] * self.blocks,
                 [cfg.MAX_V, 0.0] * self.blocks, [0.0, 0.0] * self.blocks], key=f)
        value, rate = f(z), 0.5
        for _ in range(self.iterations):
            grad = []
            for i in range(len(z)):
                bumped = list(z)
                bumped[i] += 1e-3
                grad.append((f(bumped) - value) / 1e-3)
            norm = math.sqrt(sum(g * g for g in grad)) or 1e-9
            while rate > 0.01:
                trial = project([a - rate * g / norm for a, g in zip(z, grad)])
                trial_value = f(trial)
                if trial_value < value:
                    z, value, rate = trial, trial_value, rate * 1.5
                    break
                rate /= 2
        self.z = z
        return z[0], z[1]


class MPPI(Controller):
    """Sampling MPC: perturb the previous plan and average the good samples."""

    def __init__(self, samples=120, steps=15, step=0.15, temperature=1.0, seed=0):
        self.samples, self.n, self.h = samples, steps, step
        self.temperature, self.seed = temperature, seed
        self.reset()

    def reset(self):
        self.rng = random.Random(self.seed)
        self.plan = [(cfg.MAX_V / 2, 0.0)] * self.n

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        rollouts = []
        for _ in range(self.samples):
            dv, dw, seq = 0.0, 0.0, []
            for v, w in self.plan:                    # correlated noise gives smooth arcs
                dv = 0.7 * dv + self.rng.gauss(0, 0.15)
                dw = 0.7 * dw + self.rng.gauss(0, 0.8)
                seq.append((clamp(v + dv, 0.0, cfg.MAX_V), clamp(w + dw, -cfg.MAX_W, cfg.MAX_W)))
            rollouts.append((trajectory_cost(obs.pose, seq, obs, self.h), seq))
        low = min(c for c, _ in rollouts)
        weights = [math.exp(-(c - low) / self.temperature) for c, _ in rollouts]
        total = sum(weights)
        plan = [tuple(sum(wt * seq[k][i] for wt, (_, seq) in zip(weights, rollouts)) / total
                      for i in range(2)) for k in range(self.n)]
        self.plan = plan[1:] + plan[-1:]
        return plan[0]
