import math
import config as cfg
from controllers.base import Controller
from controllers.common import arrived, solve_qp2, lookahead, wrap, ROBOT_R, MARGIN, LOOK
from controllers.go_to_goal import Lyapunov


class CBFFilter(Controller):
    """CBF-QP safety filter around any nominal controller.

    Barrier on the look-ahead point p: h = |p - p_obs|^2 - R^2,
    constraint h_dot + gamma h >= 0, which is linear in (v, w).
    """

    def __init__(self, nominal=None, gamma=1.5, sidestep=1.0):
        self.nominal = nominal or Lyapunov()
        self.gamma, self.sidestep = gamma, sidestep

    def reset(self):
        self.nominal.reset()

    def constraints(self, obs):
        c, s = math.cos(obs.pose[2]), math.sin(obs.pose[2])
        px, py = lookahead(obs.pose)
        out = []

        def add(nx, ny, h, obstacle_term):
            out.append((nx * c + ny * s, LOOK * (ny * c - nx * s), obstacle_term - self.gamma * h))

        for ox, oy, vx, vy, r in obs.obstacles:
            dx, dy = px - ox, py - oy
            R = r + ROBOT_R + MARGIN + LOOK
            if math.hypot(dx, dy) < R + 2.5:
                add(2 * dx, 2 * dy, dx * dx + dy * dy - R * R, 2 * (dx * vx + dy * vy))
        gap = ROBOT_R + LOOK
        add(1, 0, px + cfg.ARENA_HALF_X - gap, 0)
        add(-1, 0, cfg.ARENA_HALF_X - px - gap, 0)
        add(0, 1, py + cfg.ARENA_HALF_Y - gap, 0)
        add(0, -1, cfg.ARENA_HALF_Y - py - gap, 0)
        return out

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        v, w = self.nominal.act(obs)
        x, y, yaw = obs.pose
        for ox, oy, _, _, r in obs.obstacles:   # break head-on symmetry
            bearing = wrap(math.atan2(oy - y, ox - x) - yaw)
            if math.hypot(ox - x, oy - y) < r + 1.2 and abs(bearing) < 0.8:
                w += self.sidestep * (-1 if bearing >= 0 else 1) * (1 - abs(bearing) / 0.8)
        bounds = [(1, 0, -0.3), (-1, 0, -cfg.MAX_V), (0, 1, -cfg.MAX_W), (0, -1, -cfg.MAX_W)]
        solution = solve_qp2((v, w), self.constraints(obs) + bounds, weights=(1.0, 0.1))
        return solution if solution is not None else (0.0, 0.0)  # infeasible: stop
