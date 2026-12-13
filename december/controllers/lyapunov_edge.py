"""Memoryless Lyapunov expert WITHOUT a route search.

Same inputs, Lyapunov law and safety filter as lyapunov_memoryless.py. Only the aim point
differs: if something blocks the line to the goal, aim just past the edge of the blocking
group, on whichever side needs the smaller turn.
"""
import math
import config as cfg
from controllers.base import Observation
from controllers.common import solve_qp2, clamp, wrap, ROBOT_R
from controllers import lyapunov_memoryless as base

PAST = 0.15          # m beyond the obstacle's keep-out circle


def aim_point(pose, goal, obstacles):
    start = pose[:2]
    circles = [c for c in base._circles(obstacles, base.PLAN_MARGIN)
               if math.hypot(start[0] - c[0], start[1] - c[1]) > c[2]]
    if base._clear(start, goal, circles):
        return goal
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    d = math.hypot(dx, dy) or 1e-9
    ux, uy = dx / d, dy / d

    def along(c):
        return (c[0] - start[0]) * ux + (c[1] - start[1]) * uy

    # the first circle on the line, plus every circle too close to it to drive between
    blocking = [c for c in circles if not base._clear(start, goal, [c])]
    group = [min(blocking, key=along)]
    for member in group:                      # grows while we walk over it
        group += [c for c in circles if c not in group
                  and math.hypot(c[0] - member[0], c[1] - member[1]) < c[2] + member[2]]
    options = []
    for side in (1, -1):                      # left, right of the line to the goal
        nx, ny = -uy * side, ux * side
        edge = max(group, key=lambda c: (c[0] - start[0]) * nx + (c[1] - start[1]) * ny + c[2])
        aim = (edge[0] + nx * (edge[2] + PAST), edge[1] + ny * (edge[2] + PAST))
        inside = (abs(aim[0]) < cfg.ARENA_HALF_X - ROBOT_R and abs(aim[1]) < cfg.ARENA_HALF_Y - ROBOT_R)
        turn = abs(wrap(math.atan2(aim[1] - start[1], aim[0] - start[0]) - pose[2]))
        detour = math.dist(start, aim) + math.dist(aim, goal) - d
        options.append((not inside, detour + 0.5 * turn, aim))
    return min(options)[2]


def decide(features):
    if features["goal"][0] < cfg.GOAL_TOLERANCE:
        return 0.0, 0.0
    pose, goal, obstacles = base._world(features)
    aim = aim_point(pose, goal, obstacles)
    wanted = base._lyapunov.act(Observation(pose, aim))
    if math.dist(pose[:2], aim) < cfg.GOAL_TOLERANCE:
        heading = wrap(math.atan2(aim[1] - pose[1], aim[0] - pose[0]) - pose[2])
        wanted = 0.2 * math.cos(heading), clamp(2.5 * heading, -cfg.MAX_W, cfg.MAX_W)
    bounds = [(1, 0, -0.3), (-1, 0, -cfg.MAX_V), (0, 1, -cfg.MAX_W), (0, -1, -cfg.MAX_W)]
    solution = solve_qp2(wanted, base._constraints(pose, obstacles) + bounds, weights=(1.0, 0.1))
    return solution if solution is not None else base._escape_move(pose, obstacles, wanted)


class LyapunovEdge(base.LyapunovMemoryless):
    def __init__(self, policy=decide):
        super().__init__(policy)
