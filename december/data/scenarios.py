"""Randomised scenarios. The same (name, seed) always gives the same world."""
import math
import random
import config as cfg
from obstacles.static import StaticObstacles
from obstacles.dynamic import MovingObstacles
from obstacles.shapes import KINDS, make_spec

# share of a dataset's steps given to each scenario
STATIC = {"empty": 0.05, "sparse": 0.15, "medium": 0.20, "crowded": 0.25,
          "clustered": 0.15, "barrier": 0.15, "u_trap": 0.05}
MOVING = {"moving_sparse": 0.15, "moving_crowded": 0.20, "moving_slow": 0.10,
          "moving_fast": 0.15, "crossing": 0.15, "head_on": 0.10, "mixed": 0.15}
# Obstacles placed ON the straight start-goal route (static, moving or both), mostly long
# routes, some short ones. Moving ones are aimed at the route and timed to arrive when the
# robot does, in many sizes and speeds, so the controller has to give way, dodge or wait.
INTERCEPT = {"intercept_cross": 0.10, "intercept_head_on": 0.08, "intercept_swarm": 0.10,
             "intercept_big_slow": 0.07, "intercept_fast": 0.08,                 # moving only
             "path_static_few": 0.10, "path_static_dense": 0.12, "path_barrier": 0.10,   # static only
             "path_both": 0.15, "path_both_dense": 0.10}                                # static + moving
STATIC_PATH = ("path_static_few", "path_static_dense", "path_barrier")      # no moving obstacles
SCENARIOS = {**STATIC, **MOVING, **INTERCEPT}


BASE_HALF = (5.0, 4.0)


def set_arena(name=None, seed=None):
    """Set the arena size used by walls, scenarios and controllers.
    No arguments: the standard 10 x 8 m. Otherwise random, fixed by (name, seed).
    -> episode time limit in seconds."""
    if name is None:
        cfg.ARENA_HALF_X, cfg.ARENA_HALF_Y = BASE_HALF
        return 60.0
    rng = random.Random(f"arena-{name}-{seed}")
    cfg.ARENA_HALF_X = round(rng.uniform(3.0, 8.0), 2)
    cfg.ARENA_HALF_Y = round(rng.uniform(2.5, min(6.0, cfg.ARENA_HALF_X)), 2)
    size = max(cfg.ARENA_HALF_X / BASE_HALF[0], cfg.ARENA_HALF_Y / BASE_HALF[1])
    return round(min(150.0, max(30.0, 60.0 * size * rng.uniform(0.75, 1.5))), 1)


def crowding(count):
    """Keep the obstacle density when the arena size changes."""
    area = cfg.ARENA_HALF_X * cfg.ARENA_HALF_Y / (BASE_HALF[0] * BASE_HALF[1])
    return max(1, round(count * area))


def point(rng, margin=0.5):
    return (rng.uniform(-cfg.ARENA_HALF_X + margin, cfg.ARENA_HALF_X - margin),
            rng.uniform(-cfg.ARENA_HALF_Y + margin, cfg.ARENA_HALF_Y - margin))


def inside(q, margin):
    return abs(q[0]) < cfg.ARENA_HALF_X - margin and abs(q[1]) < cfg.ARENA_HALF_Y - margin


def reachable(start, goal, boxes, cell=0.15, robot=0.24):
    """Grid search: is there a way through the static boxes [(x, y, half)]?"""
    def key(q):
        return round(q[0] / cell), round(q[1] / cell)

    def free(k):
        x, y = k[0] * cell, k[1] * cell
        return inside((x, y), robot) and all(
            math.hypot(max(abs(x - bx) - h, 0), max(abs(y - by) - h, 0)) > robot for bx, by, h in boxes)

    target, stack, seen = key(goal), [key(start)], {key(start)}
    while stack:
        i, j = stack.pop()
        if abs(i - target[0]) <= 1 and abs(j - target[1]) <= 1:
            return True
        for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if n not in seen and free(n):
                seen.add(n)
                stack.append(n)
    return False


def endpoints(rng):
    """Short, long and across-the-arena routes; some close to the walls."""
    style = rng.random()
    s = min(1.0, cfg.ARENA_HALF_X / BASE_HALF[0], cfg.ARENA_HALF_Y / BASE_HALF[1])
    while True:
        margin = rng.choice([0.45, 0.6, 1.0])
        start, goal = point(rng, margin), point(rng, margin)
        distance = math.dist(start, goal)
        if style < 0.2 and 1.5 <= distance <= 3.0:
            return start, goal
        if 0.2 <= style < 0.7 and distance >= 3.0 * s:
            return start, goal
        if style >= 0.7 and distance >= 6.0 * s and start[0] * goal[0] < 0:
            return start, goal


def between(rng, start, goal, spread):
    """A point near the straight route."""
    t = rng.uniform(0.2, 0.85)
    return (start[0] + t * (goal[0] - start[0]) + rng.uniform(-spread, spread),
            start[1] + t * (goal[1] - start[1]) + rng.uniform(-spread, spread))


def static_boxes(name, rng, start, goal):
    boxes = []

    def add(q, h, gap=0.65):
        """Keep start and goal clear and leave room to pass between boxes."""
        if (inside(q, h) and math.dist(q, start) > h + 0.6 and math.dist(q, goal) > h + 0.55
                and all(math.dist(q, (x, y)) > h + o + gap for x, y, o in boxes)):
            boxes.append((q[0], q[1], h))

    def scatter(count, sizes, gap=0.65):
        wanted = len(boxes) + count
        for _ in range(400):
            if len(boxes) >= wanted:
                break
            q = between(rng, start, goal, 1.2) if rng.random() < 0.5 else point(rng, 0.3)
            add(q, rng.uniform(*sizes), gap)

    if name == "sparse":
        scatter(crowding(rng.randint(2, 4)), (0.15, 0.4))
    elif name == "medium":
        scatter(crowding(rng.randint(5, 8)), (0.15, 0.35))
    elif name == "crowded":
        scatter(crowding(rng.randint(10, 16)), (0.1, 0.3), gap=0.6)
    elif name == "clustered":
        for _ in range(crowding(rng.randint(2, 3))):
            cx, cy = between(rng, start, goal, 1.0)
            for _ in range(rng.randint(3, 5)):          # boxes may touch inside a cluster
                add((cx + rng.uniform(-0.6, 0.6), cy + rng.uniform(-0.6, 0.6)),
                    rng.uniform(0.12, 0.25), gap=-0.1)
        scatter(rng.randint(0, 3), (0.15, 0.3))
    elif name in ("barrier", "u_trap"):
        mx, my = (start[0] + goal[0]) / 2, (start[1] + goal[1]) / 2
        d = math.dist(start, goal)
        ux, uy = (goal[0] - start[0]) / d, (goal[1] - start[1]) / d     # along the route
        nx, ny = -uy, ux                                                # across it
        if name == "barrier":
            hole = rng.uniform(-1.0, 1.0)
            for i in range(-6, 7):
                s = i * 0.35
                if abs(s - hole) > 0.65 and abs(s) < rng.uniform(1.4, 2.2):
                    add((mx + nx * s, my + ny * s), 0.17, gap=-0.4)
        else:                                          # a U opening towards the start
            for i in range(-2, 3):
                add((mx + nx * i * 0.35, my + ny * i * 0.35), 0.17, gap=-0.4)
            for side in (-0.7, 0.7):
                for back in (0.35, 0.7):
                    add((mx + nx * side - ux * back, my + ny * side - uy * back), 0.17, gap=-0.4)
        scatter(rng.randint(0, 3), (0.15, 0.25))
    return boxes


def moving_items(name, rng, start, goal):
    """-> [(x, y, vx, vy, radius)]"""
    count, speed = {"moving_sparse": ((1, 3), (0.15, 0.5)), "moving_crowded": ((8, 12), (0.1, 0.45)),
                    "moving_slow": ((3, 7), (0.05, 0.25)), "moving_fast": ((3, 6), (0.45, 0.75)),
                    "crossing": ((3, 6), (0.2, 0.55)), "head_on": ((2, 4), (0.2, 0.5)),
                    "mixed": ((3, 6), (0.15, 0.55))}[name]
    wanted, items = crowding(rng.randint(*count)), []
    route = math.atan2(goal[1] - start[1], goal[0] - start[0])
    for _ in range(600):
        if len(items) >= wanted:
            break
        r, v = rng.uniform(0.15, 0.35), rng.uniform(*speed)
        q, heading = point(rng, r + 0.1), rng.uniform(-math.pi, math.pi)
        if name == "crossing":
            side = rng.choice([-1, 1])
            cx, cy = between(rng, start, goal, 0.2)
            reach = rng.uniform(0.8, 2.5)
            q = (cx - side * reach * -math.sin(route), cy - side * reach * math.cos(route))
            heading = route + side * math.pi / 2 + rng.uniform(-0.3, 0.3)
        elif name == "head_on":
            q = between(rng, start, goal, 0.4)
            heading = route + math.pi + rng.uniform(-0.25, 0.25)
        if (inside(q, r + 0.05) and math.dist(q, start) > 1.8 and math.dist(q, goal) > 0.9
                and all(math.dist(q, i[:2]) > r + i[4] + 0.2 for i in items)):
            items.append((q[0], q[1], v * math.cos(heading), v * math.sin(heading), r))
    return items


def route_blocked(start, goal, boxes, clear=0.4):
    """Does some box come within `clear` of the straight start-goal line?"""
    ax, ay = start[:2]
    dx, dy = goal[0] - ax, goal[1] - ay
    for x, y, h in boxes:
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        if math.hypot(x - ax - t * dx, y - ay - t * dy) < h + clear:
            return True
    return False


def far_endpoints(rng):
    """For the on-route scenarios: 60% far apart, 25% medium, 15% close."""
    s = min(1.0, cfg.ARENA_HALF_X / BASE_HALF[0], cfg.ARENA_HALF_Y / BASE_HALF[1])
    style = rng.random()
    while True:
        margin = rng.choice([0.45, 0.6, 1.0])
        start, goal = point(rng, margin), point(rng, margin)
        d = math.dist(start, goal)
        if style < 0.15 and 1.5 <= d <= 3.0:
            return start, goal
        if 0.15 <= style < 0.4 and 3.0 * s <= d <= 6.0 * s:
            return start, goal
        if style >= 0.4 and d >= 6.0 * s and start[0] * goal[0] < 0:
            return start, goal


def path_boxes(name, rng, start, goal):
    """Static boxes [(x, y, half)] with several of them on the route."""
    if name in ("intercept_cross", "intercept_head_on", "intercept_swarm", "intercept_big_slow",
                "intercept_fast"):
        return []
    boxes = []
    d = math.dist(start, goal)
    ux, uy = (goal[0] - start[0]) / d, (goal[1] - start[1]) / d
    nx, ny = -uy, ux

    def add(q, h, gap=0.55):
        if (inside(q, h) and math.dist(q, start) > h + 0.6 and math.dist(q, goal) > h + 0.55
                and all(math.dist(q, (x, y)) > h + o + gap for x, y, o in boxes)):
            boxes.append((q[0], q[1], h))

    def on_route(count, sizes, lateral):
        for _ in range(count * 30):
            if len(boxes) >= count:
                break
            t, off = rng.uniform(0.2, 0.85), rng.uniform(-lateral, lateral)
            add((start[0] + t * (goal[0] - start[0]) + off * nx,
                 start[1] + t * (goal[1] - start[1]) + off * ny), rng.uniform(*sizes))

    def scatter(count, sizes):
        for _ in range(count * 30):
            if len(boxes) >= count:
                break
            add(between(rng, start, goal, 1.3), rng.uniform(*sizes))

    if name == "path_static_few":
        on_route(rng.randint(1, 3), (0.15, 0.5), 0.15)
    elif name == "path_static_dense":
        on_route(rng.randint(3, 5), (0.12, 0.4), 0.45)
        scatter(len(boxes) + rng.randint(2, 4), (0.12, 0.35))
    elif name == "path_barrier":
        hole = rng.choice([-1, 1]) * rng.uniform(0.6, 1.3)   # the gap is off the straight line
        half = rng.uniform(1.8, 2.4)
        mx, my = (start[0] + goal[0]) / 2, (start[1] + goal[1]) / 2
        for i in range(-7, 8):
            q = i * 0.35
            if abs(q) < half and abs(q - hole) > 0.65:
                add((mx + nx * q, my + ny * q), 0.17, gap=-0.4)
    elif name == "path_both":
        on_route(rng.randint(1, 2), (0.15, 0.45), 0.2)
    elif name == "path_both_dense":
        on_route(rng.randint(3, 4), (0.12, 0.4), 0.45)
        scatter(len(boxes) + rng.randint(1, 3), (0.12, 0.3))
    return boxes


def intercept_items(name, rng, start, goal, boxes=()):
    """-> [(x, y, vx, vy, radius)] heading for the straight start-goal route, each one
    timed to reach its meeting point about when the robot (about 0.55 m/s) does."""
    # count, speed, radius, crossing angle to the route in degrees (None: any direction)
    spec = {"intercept_cross": ((2, 4), (0.25, 0.6), (0.12, 0.45), (70, 110)),
            "intercept_head_on": ((1, 3), (0.2, 0.5), (0.12, 0.4), (160, 200)),
            "intercept_swarm": ((5, 8), (0.2, 0.7), (0.1, 0.5), None),
            "intercept_big_slow": ((1, 3), (0.05, 0.25), (0.35, 0.6), None),
            "intercept_fast": ((2, 4), (0.6, 0.95), (0.1, 0.3), (40, 140)),
            "path_both": ((2, 3), (0.15, 0.6), (0.12, 0.5), None),
            "path_both_dense": ((3, 5), (0.15, 0.6), (0.12, 0.5), None)}[name]
    count, speed, radius, angle = spec
    wanted = rng.randint(*count)
    if name == "intercept_swarm":
        wanted = crowding(wanted)
    route = math.atan2(goal[1] - start[1], goal[0] - start[0])
    d = math.dist(start, goal)
    items = []
    for _ in range(wanted * 80):
        if len(items) >= wanted:
            break
        t = rng.uniform(0.2, 0.85)                       # where along the route they meet
        eta = t * d / 0.55 * rng.uniform(0.8, 1.25)
        off = rng.uniform(-0.2, 0.2)                     # a clipping hit, not always dead centre
        mx = start[0] + t * (goal[0] - start[0]) - off * math.sin(route)
        my = start[1] + t * (goal[1] - start[1]) + off * math.cos(route)
        heading = route + (math.radians(rng.choice([-1, 1]) * rng.uniform(*angle)) if angle
                           else rng.uniform(-math.pi, math.pi))
        v, r = rng.uniform(*speed), rng.uniform(*radius)
        q = (mx - v * eta * math.cos(heading), my - v * eta * math.sin(heading))
        if (inside(q, r + 0.05) and math.dist(q, start) > 1.5 + r and math.dist(q, goal) > 0.8 + r
                and all(math.dist(q, i[:2]) > r + i[4] + 0.2 for i in items)
                and all(math.dist(q, (x, y)) > r + h + 0.25 for x, y, h in boxes)):
            items.append((q[0], q[1], v * math.cos(heading), v * math.sin(heading), r))
    return items


def build(name, seed):
    """-> (start (x, y, yaw), goal (x, y), [obstacle sets])"""
    rng = random.Random(f"{name}-{seed}")
    for _ in range(200):
        start, goal = far_endpoints(rng) if name in INTERCEPT else endpoints(rng)
        kind = name if name in STATIC else ("sparse" if name == "mixed" else None)
        boxes = static_boxes(kind, rng, start, goal) if kind else []
        if name.startswith("path_"):
            boxes = path_boxes(name, rng, start, goal)
            if not (route_blocked(start, goal, boxes) and reachable(start, goal, boxes)):
                continue
        if reachable(start, goal, boxes):
            break
    sets = []
    shaped = name in INTERCEPT            # the on-route scenarios use mixed obstacle shapes
    pick = random.Random(f"shape-{name}-{seed}")

    def specs(radii):
        return [make_spec(pick.choices(KINDS, (3, 3, 5, 3, 3, 3))[0], r, pick.uniform(-math.pi, math.pi))
                for r in radii]

    if boxes:
        sets.append(StaticObstacles([(x, y) for x, y, _ in boxes], [h for _, _, h in boxes],
                                    shapes=specs([h * math.sqrt(2) for _, _, h in boxes]) if shaped else None))
    items = []
    if name in MOVING:
        items = moving_items(name, rng, start, goal)
    elif name in INTERCEPT and name not in STATIC_PATH:
        items = intercept_items(name, rng, start, goal, boxes)
    if items:
        sets.append(MovingObstacles([i[:4] for i in items], [i[4] for i in items],
                                    shapes=specs([i[4] for i in items]) if shaped else None))
    return (start[0], start[1], rng.uniform(-math.pi, math.pi)), goal, sets
