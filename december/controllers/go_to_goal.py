"""Goal reaching only, no obstacle avoidance."""
import math
import config as cfg
from controllers.base import Controller
from controllers.common import arrived, goal_polar, clamp


class GoToGoal(Controller):
    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        _, error = goal_polar(obs)
        return cfg.MAX_V * max(0.0, math.cos(error)), clamp(2.5 * error, -cfg.MAX_W, cfg.MAX_W)


class Lyapunov(Controller):
    """Polar law from V = (rho^2 + alpha^2) / 2."""

    def __init__(self, k_rho=0.8, k_alpha=2.0):
        self.k_rho, self.k_alpha = k_rho, k_alpha

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        rho, a = goal_polar(obs)
        v = self.k_rho * rho * math.cos(a)
        w = self.k_alpha * a + self.k_rho * math.sin(a) * math.cos(a)
        return clamp(v, -cfg.MAX_V, cfg.MAX_V), clamp(w, -cfg.MAX_W, cfg.MAX_W)
