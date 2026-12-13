"""A small neural-network policy. Train it with: python -m training.train_rl"""
import json
import math
import os
import config as cfg
from controllers.base import Controller
from controllers.common import arrived, goal_polar, LIDAR_MAX, wrap, clamp

WEIGHTS = os.path.join(os.path.dirname(__file__), "rl_weights.json")
SECTORS, HIDDEN = 7, 10
INPUTS = SECTORS * 2 + 3
SIZE = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * 2


def features(obs):
    """Lidar closeness in 7 front/side sectors (now and its change) plus the goal."""
    near = [0.0] * SECTORS
    for a, d in obs.scan:
        if abs(a) < 2.0:
            i = min(SECTORS - 1, int((a + 2.0) / 4.0 * SECTORS))
            near[i] = max(near[i], clamp((2.0 - d) / 1.8, 0.0, 1.0))
    rho, a = goal_polar(obs)
    return near, [min(rho, 5.0) / 5.0, math.sin(a), math.cos(a)]


def forward(theta, x):
    k, hidden = 0, []
    for _ in range(HIDDEN):
        total = theta[k + INPUTS]
        for i in range(INPUTS):
            total += theta[k + i] * x[i]
        hidden.append(math.tanh(total))
        k += INPUTS + 1
    out = []
    for _ in range(2):
        out.append(math.tanh(theta[k + HIDDEN] + sum(theta[k + i] * hidden[i] for i in range(HIDDEN))))
        k += HIDDEN + 1
    return out


class RLPolicy(Controller):
    def __init__(self, theta=None):
        if theta is None:
            if not os.path.exists(WEIGHTS):
                raise FileNotFoundError("no trained policy yet: run python -m training.train_rl")
            with open(WEIGHTS) as f:
                theta = json.load(f)
        self.theta = theta
        self.reset()

    def reset(self):
        self.previous = None

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        near, goal = features(obs)
        change = [clamp((n - p) * 5, -1, 1) for n, p in zip(near, self.previous or near)]
        self.previous = near
        a, b = forward(self.theta, near + change + goal)
        return cfg.MAX_V * (a + 1) / 2, cfg.MAX_W * b
