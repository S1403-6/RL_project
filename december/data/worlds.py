"""Scenario worlds, each checked against its own definition before it is used.

    start, goal, sets = build(name, seed)          # same (name, seed) -> same world

Nothing here looks at how a controller performs. A draw that does not match its scenario
(too few obstacles, incomplete U, ...) is redrawn.
"""
import math
import random
from data import scenarios as sc
from data.collect_samesize import layout, HALF
from obstacles.static import StaticObstacles
from obstacles.dynamic import MovingObstacles

RADIUS = HALF                                   # moving obstacles: same width as the boxes
STATIC = ["sparse", "medium", "crowded", "clustered", "barrier", "u_trap"]
MOVING = ["moving_sparse", "moving_crowded", "moving_slow", "moving_fast", "crossing", "head_on", "mixed"]
# (fewest, most) obstacles that make the scenario what its name says
BOXES = {"sparse": (2, 4), "medium": (5, 8), "crowded": (9, 13), "clustered": (4, 14),
         "barrier": (3, 11), "u_trap": (5, 8), "mixed": (2, 4)}
MOVERS = {"moving_sparse": (1, 3), "moving_crowded": (8, 12), "moving_slow": (3, 7),
          "moving_fast": (3, 6), "crossing": (3, 6), "head_on": (2, 4), "mixed": (3, 6)}
SPEEDS = {"moving_sparse": (0.15, 0.5), "moving_crowded": (0.1, 0.45), "moving_slow": (0.05, 0.25),
          "moving_fast": (0.45, 0.75), "crossing": (0.2, 0.55), "head_on": (0.2, 0.5), "mixed": (0.15, 0.55)}


def u_positions(start, goal):
    """Where the five boxes of the U have to be."""
    mx, my = (start[0] + goal[0]) / 2, (start[1] + goal[1]) / 2
    d = math.dist(start, goal)
    ux, uy = (goal[0] - start[0]) / d, (goal[1] - start[1]) / d
    nx, ny = -uy, ux
    back = [(mx + nx * i * 0.5, my + ny * i * 0.5) for i in (-1, 0, 1)]
    return back + [(mx + nx * s - ux * 0.55, my + ny * s - uy * 0.55) for s in (-0.5, 0.5)]


def largest_group(boxes, near=1.1):
    """Most boxes linked by gaps too narrow to drive through."""
    left, best = list(boxes), 0
    while left:
        group = [left.pop()]
        for a in group:
            linked = [b for b in left if math.dist(a[:2], b[:2]) < near]
            group += linked
            left = [b for b in left if b not in linked]
        best = max(best, len(group))
    return best


def valid(name, start, goal, boxes, movers):
    if name in BOXES and not BOXES[name][0] <= len(boxes) <= BOXES[name][1]:
        return False
    if name in MOVERS and not MOVERS[name][0] <= len(movers) <= MOVERS[name][1]:
        return False
    if name == "clustered":
        return largest_group(boxes) >= 3
    if name == "barrier":
        return sc.route_blocked(start, goal, boxes, clear=0.26)
    if name == "u_trap":
        return all(any(math.dist(p, b[:2]) < 1e-6 for b in boxes) for p in u_positions(start, goal))
    return True


class Movers(MovingObstacles):
    """Constant speed; bounce off walls, static boxes and each other. They ignore the robot."""

    def __init__(self, items, boxes=()):
        super().__init__(items, RADIUS)
        self.boxes = list(boxes)

    def update(self, dt):
        for i, a in enumerate(self.items):
            nx, ny = a[0] + a[2] * dt, a[1] + a[3] * dt
            for bx, by, h in self.boxes:
                px, py = max(bx - h, min(nx, bx + h)), max(by - h, min(ny, by + h))
                d = math.hypot(nx - px, ny - py)
                if d < RADIUS and d > 1e-9:
                    ux, uy = (nx - px) / d, (ny - py) / d
                    into = a[2] * ux + a[3] * uy
                    if into < 0:
                        a[2], a[3] = a[2] - 2 * into * ux, a[3] - 2 * into * uy
            for b in self.items[i + 1:]:
                dx, dy = b[0] - a[0], b[1] - a[1]
                d = math.hypot(dx, dy)
                if 1e-9 < d < 2 * RADIUS:
                    ux, uy = dx / d, dy / d
                    closing = (a[2] - b[2]) * ux + (a[3] - b[3]) * uy
                    if closing > 0:          # equal masses: swap the speeds along the line
                        a[2], a[3] = a[2] - closing * ux, a[3] - closing * uy
                        b[2], b[3] = b[2] + closing * ux, b[3] + closing * uy
        super().update(dt)                   # moves them and bounces off the walls


def draw(name, seed):
    """-> (start (x, y, yaw), goal, boxes [(x, y, half)], movers [(x, y, vx, vy)])"""
    rng = random.Random(f"world-{name}-{seed}")
    for _ in range(3000):
        start, goal = sc.endpoints(rng)
        boxes, movers = [], []
        if name in STATIC or name == "mixed":
            boxes = layout("sparse" if name == "mixed" else name, rng, start, goal)
            if not sc.reachable(start, goal, boxes):
                continue
        if name in MOVING:
            for x, y, vx, vy, _ in sc.moving_items(name, rng, start, goal):
                clear_of_boxes = all(math.hypot(max(abs(x - bx) - h, 0), max(abs(y - by) - h, 0)) > RADIUS + 0.05
                                     for bx, by, h in boxes)
                if (sc.inside((x, y), RADIUS + 0.05) and clear_of_boxes
                        and all(math.dist((x, y), m[:2]) > 2 * RADIUS + 0.05 for m in movers)):
                    movers.append((x, y, vx, vy))
        if valid(name, start, goal, boxes, movers):
            return (start[0], start[1], rng.uniform(-math.pi, math.pi)), goal, boxes, movers
    raise RuntimeError(f"no valid world for {name} seed {seed}")


def build(name, seed):
    start, goal, boxes, movers = draw(name, seed)
    sets = []
    if boxes:
        sets.append(StaticObstacles([(x, y) for x, y, _ in boxes], HALF))
    if movers:
        sets.append(Movers(movers, boxes))
    return start, goal, sets
