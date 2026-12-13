"""Lyapunov expert with no decision memory.

    features = features_from(obs)     # everything the decision may use
    v, w = decide(features)           # pure function: same features -> same command

1. If tracked obstacles block the straight line to the goal, find the shortest way round
   them (grid search over what is tracked right now, built from scratch every step).
2. Lyapunov law towards a point on that way.
3. CBF safety filter; if no command satisfies it, take the move that keeps the most clearance.
"""
import heapq
import math
import config as cfg
from controllers.base import Controller
from controllers.common import solve_qp2, clearance, unicycle, lookahead, clamp, wrap, ROBOT_R, LOOK
from controllers.go_to_goal import Lyapunov
from controllers.base import Observation

NEAREST = 12            # obstacles the expert (and the learner) gets
CBF_MARGIN = 0.05       # extra distance in the safety filter
PLAN_MARGIN = 0.10      # the route keeps a little more, so the filter accepts it
GAMMA = 2.0
CELL = 0.2
CARROT = 0.9            # m: how far along the route to aim
AHEAD = 0.7             # s: moving obstacles also block where they will be
MOVING = 0.12           # m/s
_lyapunov = Lyapunov(k_rho=1.0, k_alpha=2.5)


def features_from(obs):
    """Goal as (distance, bearing), pose, and the nearest obstacles in the robot frame."""
    x, y, yaw = (round(a, 4) for a in obs.pose)
    dx, dy = obs.goal[0] - x, obs.goal[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    near = sorted(obs.obstacles, key=lambda o: math.hypot(o[0] - x, o[1] - y) - o[4])[:NEAREST]
    return {"goal": [round(math.hypot(dx, dy), 4), round(wrap(math.atan2(dy, dx) - yaw), 4)],
            "pose": [x, y, yaw],
            # relative position and velocity, radius: [ahead, left, v_ahead, v_left, r]
            "obstacles": [[round(a, 4) for a in ((ox - x) * c + (oy - y) * s, -(ox - x) * s + (oy - y) * c,
                                                 vx * c + vy * s, -vx * s + vy * c, r)]
                          for ox, oy, vx, vy, r in near]}


def _world(features):
    """-> pose, goal (x, y), obstacles [(x, y, vx, vy, r)] in the odometry frame."""
    x, y, yaw = features["pose"]
    rho, bearing = features["goal"]
    c, s = math.cos(yaw), math.sin(yaw)
    goal = (x + rho * math.cos(yaw + bearing), y + rho * math.sin(yaw + bearing))
    obstacles = [(x + a * c - l * s, y + a * s + l * c, va * c - vl * s, va * s + vl * c, r)
                 for a, l, va, vl, r in features["obstacles"]]
    return (x, y, yaw), goal, obstacles


# ---------------------------------------------------------------- 1. way round
def _circles(obstacles, margin):
    out = []
    for x, y, vx, vy, r in obstacles:
        keep = r + ROBOT_R + margin
        out.append((x, y, keep))
        if math.hypot(vx, vy) > MOVING:
            out.append((x + vx * AHEAD, y + vy * AHEAD, keep))
    return out


def _clear(a, b, circles):
    """Is the straight segment a-b outside every circle?"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy or 1e-12
    for cx, cy, r in circles:
        t = max(0.0, min(1.0, ((cx - a[0]) * dx + (cy - a[1]) * dy) / length2))
        if (a[0] + t * dx - cx) ** 2 + (a[1] + t * dy - cy) ** 2 < r * r:
            return False
    return True


def _route(start, goal, yaw, circles):
    """A* on a grid. Being inside a circle is very expensive rather than impossible."""
    nx = int((cfg.ARENA_HALF_X - ROBOT_R) / CELL)
    ny = int((cfg.ARENA_HALF_Y - ROBOT_R) / CELL)

    def cell(p):
        return (max(-nx, min(nx, round(p[0] / CELL))), max(-ny, min(ny, round(p[1] / CELL))))

    penalty = {}
    for cx, cy, r in circles:
        for i in range(int((cx - r) / CELL) - 1, int((cx + r) / CELL) + 2):
            for j in range(int((cy - r) / CELL) - 1, int((cy + r) / CELL) + 2):
                depth = r - math.hypot(i * CELL - cx, j * CELL - cy)
                if depth > 0:
                    penalty[i, j] = max(penalty.get((i, j), 0.0), 20.0 + 100.0 * depth)
    first, last = cell(start), cell(goal)
    best, parent = {first: 0.0}, {}
    queue = [(0.0, 0.0, first)]
    steps = [(i, j, math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    while queue:
        _, cost, node = heapq.heappop(queue)
        if node == last:
            break
        if cost > best[node]:
            continue
        for i, j, length in steps:
            nxt = (node[0] + i, node[1] + j)
            if abs(nxt[0]) > nx or abs(nxt[1]) > ny:
                continue
            new = cost + length * CELL * (1.0 + penalty.get(nxt, 0.0))
            if node == first:                     # prefer where the robot already faces
                new += 0.25 * abs(wrap(math.atan2(j, i) - yaw))
            if new < best.get(nxt, float("inf")):
                best[nxt], parent[nxt] = new, node
                heapq.heappush(queue, (new + math.hypot(nxt[0] - last[0], nxt[1] - last[1]) * CELL, new, nxt))
    path, node = [], last
    while node in parent:
        path.append((node[0] * CELL, node[1] * CELL))
        node = parent[node]
    return path[::-1]


def _aim_point(pose, goal, obstacles):
    start = pose[:2]
    circles = _circles(obstacles, PLAN_MARGIN)
    if _clear(start, goal, circles):
        return goal
    path = _route(start, goal, pose[2], circles)
    if not path:
        return goal
    # circles the robot or the goal is already inside must not hide the whole route
    visible = [c for c in circles if math.hypot(start[0] - c[0], start[1] - c[1]) > c[2]]
    aim, travelled, previous = path[0], 0.0, start
    for point in path:
        travelled += math.dist(previous, point)
        previous = point
        if travelled > CARROT or not _clear(start, point, visible):
            break
        aim = point
    return aim


# ---------------------------------------------------------------- 3. safety
def _constraints(pose, obstacles):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    px, py = lookahead(pose)
    out = []

    def add(nx, ny, h, moving_term):
        out.append((nx * c + ny * s, LOOK * (ny * c - nx * s), moving_term - GAMMA * h))

    for ox, oy, vx, vy, r in obstacles:
        dx, dy = px - ox, py - oy
        keep = r + ROBOT_R + CBF_MARGIN
        if math.hypot(dx, dy) < keep + 2.0:
            add(2 * dx, 2 * dy, dx * dx + dy * dy - keep * keep, 2 * (dx * vx + dy * vy))
    gap = ROBOT_R + 0.05
    add(1, 0, px + cfg.ARENA_HALF_X - gap, 0)
    add(-1, 0, cfg.ARENA_HALF_X - px - gap, 0)
    add(0, 1, py + cfg.ARENA_HALF_Y - gap, 0)
    add(0, -1, cfg.ARENA_HALF_Y - py - gap, 0)
    return out


def _escape_move(pose, obstacles, wanted):
    """No command satisfies the filter: take the one that keeps the most clearance."""
    def score(move):
        v, w = move
        state, worst = pose, float("inf")
        for k in range(1, 9):
            state = unicycle(state, v, w, 0.1)
            worst = min(worst, clearance(state[0], state[1], obstacles, 0.1 * k))
        return round(worst, 3), -abs(v - wanted[0]) - 0.1 * abs(w - wanted[1])

    return max(((v, w) for v in (-0.3, 0.0, 0.3, 0.55, 0.8) for w in (-2.0, -1.0, 0.0, 1.0, 2.0)), key=score)


# ---------------------------------------------------------------- the decision
def decide(features):
    if features["goal"][0] < cfg.GOAL_TOLERANCE:
        return 0.0, 0.0
    pose, goal, obstacles = _world(features)
    aim = _aim_point(pose, goal, obstacles)
    wanted = _lyapunov.act(Observation(pose, aim))
    if math.dist(pose[:2], aim) < cfg.GOAL_TOLERANCE:      # aim point very close: keep moving
        heading = wrap(math.atan2(aim[1] - pose[1], aim[0] - pose[0]) - pose[2])
        wanted = 0.2 * math.cos(heading), clamp(2.5 * heading, -cfg.MAX_W, cfg.MAX_W)
    bounds = [(1, 0, -0.3), (-1, 0, -cfg.MAX_V), (0, 1, -cfg.MAX_W), (0, -1, -cfg.MAX_W)]
    solution = solve_qp2(wanted, _constraints(pose, obstacles) + bounds, weights=(1.0, 0.1))
    return solution if solution is not None else _escape_move(pose, obstacles, wanted)


class LyapunovMemoryless(Controller):
    """Adapter for the simulator. `policy` can be replaced by a trained model."""

    def __init__(self, policy=decide):
        self.policy = policy
        self.features = None

    def act(self, obs):
        self.features = features_from(obs)
        return self.policy(self.features)
