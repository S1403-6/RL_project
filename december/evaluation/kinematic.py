"""Fast 2D simulator (no PyBullet, exact pose) for comparing controllers."""
import math
import random
import time
import config as cfg
from controllers.base import Observation
from controllers.common import clearance, unicycle, clamp, ROBOT_R
from obstacles.static import StaticObstacles
from obstacles.dynamic import MovingObstacles

N_RAYS = 72


def lidar(pose, obstacles, max_range=8.0):
    x, y, yaw = pose
    scan = []
    for i in range(N_RAYS):
        a = -math.pi + 2 * math.pi * i / N_RAYS
        c, s = math.cos(yaw + a), math.sin(yaw + a)
        best = max_range
        if c:
            best = min(best, (math.copysign(cfg.ARENA_HALF_X - 0.05, c) - x) / c)
        if s:
            best = min(best, (math.copysign(cfg.ARENA_HALF_Y - 0.05, s) - y) / s)
        for ox, oy, _, _, r in obstacles:
            b = (ox - x) * c + (oy - y) * s
            disc = b * b - ((ox - x) ** 2 + (oy - y) ** 2 - r * r)
            if disc > 0 and b > 0:
                best = min(best, b - math.sqrt(disc))
        scan.append((a, max(best, 0.0)))
    return scan


def scenario(kind, seed):
    rng = random.Random(seed)
    if kind == "static":
        base = StaticObstacles()
        positions = [(x + rng.uniform(-0.3, 0.3), y + rng.uniform(-0.3, 0.3)) for x, y in base.positions]
        return StaticObstacles(positions)
    return MovingObstacles(seed=seed)


def run(controller, obstacles, seed=0, max_time=60.0, dt=cfg.CONTROL_DT):
    rng = random.Random(seed)
    controller.reset()
    x, y, _ = cfg.START
    pose = (x, y, rng.uniform(-0.2, 1.4))
    min_gap, length, compute, steps = float("inf"), 0.0, 0.0, int(max_time / dt)
    outcome = "timeout"
    for step in range(steps):
        states = obstacles.states()
        obs = Observation(pose, cfg.GOAL, lidar(pose, states), states, dt)
        began = time.perf_counter()
        v, w = controller.act(obs)
        compute += time.perf_counter() - began
        v, w = clamp(v, -cfg.MAX_V, cfg.MAX_V), clamp(w, -cfg.MAX_W, cfg.MAX_W)
        new = unicycle(pose, v, w, dt)
        length += math.dist(new[:2], pose[:2])
        pose = new
        obstacles.update(dt)
        gap = clearance(pose[0], pose[1], obstacles.states())
        min_gap = min(min_gap, gap)
        if gap < -0.03:          # the robot circle is slightly bigger than the robot
            outcome = "collision"
            break
        if math.dist(pose[:2], cfg.GOAL) < cfg.GOAL_TOLERANCE:
            outcome = "success"
            break
    return {"outcome": outcome, "time_s": (step + 1) * dt, "path_m": length,
            "min_clearance_m": min_gap, "ms_per_step": 1000 * compute / (step + 1)}
