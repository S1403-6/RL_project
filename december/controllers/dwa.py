import math
import config as cfg
from controllers.base import Controller
from controllers.common import arrived, clearance, unicycle, clamp, wrap, MARGIN


class DWA(Controller):
    """Dynamic window approach with constant-velocity obstacle prediction."""

    def __init__(self, horizon=2.0, step=0.2, accel=2.0, alpha=6.0):
        self.horizon, self.step, self.accel, self.alpha = horizon, step, accel, alpha
        self.reset()

    def reset(self):
        self.last = (0.0, 0.0)

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        v0, w0 = self.last
        window = 0.25
        v_lo, v_hi = max(0.0, v0 - self.accel * window), min(cfg.MAX_V, v0 + self.accel * window)
        w_lo, w_hi = max(-cfg.MAX_W, w0 - self.alpha * window), min(cfg.MAX_W, w0 + self.alpha * window)
        best, best_score = (0.0, cfg.MAX_W / 2), -float("inf")
        for i in range(7):
            v = v_lo + (v_hi - v_lo) * i / 6
            for j in range(15):
                w = w_lo + (w_hi - w_lo) * j / 14
                pose, gap, t_safe = obs.pose, float("inf"), self.horizon
                for k in range(1, int(self.horizon / self.step) + 1):
                    pose = unicycle(pose, v, w, self.step)
                    c = clearance(pose[0], pose[1], obs.obstacles, k * self.step)
                    gap = min(gap, c)
                    if c < MARGIN / 2:
                        t_safe = (k - 1) * self.step
                        break
                if t_safe < 0.4 + v / self.accel:       # could not stop in time
                    continue
                dx, dy = obs.goal[0] - pose[0], obs.goal[1] - pose[1]
                heading = abs(wrap(math.atan2(dy, dx) - pose[2]))
                score = (-math.hypot(dx, dy) - 0.2 * heading + 0.8 * clamp(gap, 0, 0.5)
                         + 0.3 * v + 0.5 * t_safe)
                if score > best_score:
                    best, best_score = (v, w), score
        self.last = best
        return best
