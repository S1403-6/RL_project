"""Obstacle shapes. A spec is {"shape": kind, "size": [..], "yaw": rad}; build one with
make_spec(kind, R, yaw) from its bounding radius R (the circle the controllers are given).

    circle    size [r]
    square    size [half]
    rect      size [half_x, half_y]       long and thin, any heading
    triangle  size [circumradius]
    lshape    size [a, t]                 two arms of length 2a, thickness 2t
    cross     size [a, t]                 plus sign

All are 0.5 m tall, so the lidar and the contacts see the real outline.
"""
import math
import pybullet as p

KINDS = ("circle", "square", "rect", "triangle", "lshape", "cross")
HEIGHT = 0.5


def make_spec(kind, radius, yaw=0.0, aspect=2.4):
    R = radius
    if kind == "circle":
        size = [R]
    elif kind == "square":
        size = [R / math.sqrt(2)]
    elif kind == "rect":
        hy = R / math.sqrt(1 + aspect ** 2)
        size = [aspect * hy, hy]
    elif kind == "triangle":
        size = [R]
    elif kind == "lshape":
        a = R / math.sqrt(2)
        size = [a, 0.3 * a]
    elif kind == "cross":
        a = R / math.hypot(1, 0.3)
        size = [a, 0.3 * a]
    else:
        raise ValueError(kind)
    return {"shape": kind, "size": [round(s, 4) for s in size], "yaw": round(yaw, 4)}


def bounding_radius(spec):
    k, s = spec["shape"], spec["size"]
    return {"circle": lambda: s[0], "square": lambda: s[0] * math.sqrt(2),
            "rect": lambda: math.hypot(s[0], s[1]), "triangle": lambda: s[0],
            "lshape": lambda: s[0] * math.sqrt(2), "cross": lambda: math.hypot(s[0], s[1])}[k]()


def _triangle(R, yaw):
    top = [(R * math.cos(yaw + k * 2 * math.pi / 3), R * math.sin(yaw + k * 2 * math.pi / 3)) for k in range(3)]
    verts = [[x, y, z] for z in (-HEIGHT / 2, HEIGHT / 2) for x, y in top]
    faces = [0, 2, 1, 3, 4, 5]                                    # bottom, top
    for k in range(3):
        a, b = k, (k + 1) % 3
        faces += [a, b, b + 3, a, b + 3, a + 3]
    return verts, faces


def create(world, spec, position, color):
    """Spawn a fixed body whose origin is the shape centre; returns its id."""
    c, kind, s, yaw = world.client, spec["shape"], spec["size"], spec["yaw"]
    z = HEIGHT / 2
    orientation = p.getQuaternionFromEuler([0, 0, yaw])
    if kind == "circle":
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=s[0], height=HEIGHT, physicsClientId=c)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=s[0], length=HEIGHT, rgbaColor=color, physicsClientId=c)
        orientation = [0, 0, 0, 1]
    elif kind in ("square", "rect"):
        half = [s[0], s[-1], HEIGHT / 2]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=c)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color, physicsClientId=c)
    elif kind == "triangle":
        verts, faces = _triangle(s[0], yaw)
        col = p.createCollisionShape(p.GEOM_MESH, vertices=verts, physicsClientId=c)     # convex hull
        vis = p.createVisualShape(p.GEOM_MESH, vertices=verts, indices=faces, rgbaColor=color, physicsClientId=c)
        orientation = [0, 0, 0, 1]
    else:                                                          # compound of two boxes
        a, t = s
        arms = ([((0, -a + t), (a, t)), ((a - t, 0), (t, a))] if kind == "lshape"
                else [((0, 0), (a, t)), ((0, 0), (t, a))])
        positions = [[x, y, 0] for (x, y), _ in arms]
        halves = [[hx, hy, HEIGHT / 2] for _, (hx, hy) in arms]
        n = len(arms)
        col = p.createCollisionShapeArray([p.GEOM_BOX] * n, halfExtents=halves, collisionFramePositions=positions,
                                          physicsClientId=c)
        vis = p.createVisualShapeArray([p.GEOM_BOX] * n, halfExtents=halves, visualFramePositions=positions,
                                       rgbaColors=[color] * n, physicsClientId=c)
    return p.createMultiBody(0, col, vis, [position[0], position[1], z], orientation, physicsClientId=c)
