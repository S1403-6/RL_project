"""Make one top-down video per dataset that is already in Drive (default 2x speed).

For each `<env>_<expert>[_varied]` dataset it takes the successful episode of the
crowded scenario with the longest start-to-goal distance (`crowded` / `moving_crowded`) straight out of the tar in Drive
(only that episode is read), and draws it with a tiny pure-Python rasteriser piped
into ffmpeg: arena, obstacles (static squares, moving circles with velocity), the
true robot path, lidar rays, the odometry estimate and the goal.

    python -m data.visualize                 # every dataset found in Drive
    python -m data.visualize --only static_vfh moving_orca --speed 2
    python -m data.visualize --scenario mixed --out my_videos

Needs `rclone` (remote gdrive) and `ffmpeg`. Nothing is written to the datasets.
"""
import argparse
import csv
import gzip
import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

REMOTE = "gdrive:rl/gail_airl"
HERE = os.path.dirname(os.path.abspath(__file__))

BG, WALL, GRID = (24, 26, 33), (90, 95, 110), (36, 39, 48)
STATIC, MOVING = (150, 150, 160), (231, 76, 60)
ROBOT, TRAIL, ODOM = (52, 152, 219), (52, 152, 219), (243, 156, 18)
GOAL, START, LIDAR = (46, 204, 113), (200, 200, 200), (60, 70, 90)


# ----------------------------------------------------------------- drawing
class Canvas:
    def __init__(self, w, h, base=None):
        self.w, self.h = w, h
        self.buf = bytearray(base) if base else bytearray(bytes(BG) * (w * h))

    def px(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.buf[i:i + 3] = bytes(c)

    def rect(self, x0, y0, x1, y1, c):
        x0, x1 = max(0, x0), min(self.w - 1, x1)
        if x0 > x1:
            return
        row = bytes(c) * (x1 - x0 + 1)
        for y in range(max(0, y0), min(self.h - 1, y1) + 1):
            i = (y * self.w + x0) * 3
            self.buf[i:i + len(row)] = row

    def disc(self, cx, cy, r, c):
        for y in range(int(cy - r), int(cy + r) + 1):
            d = r * r - (y - cy) ** 2
            if d >= 0:
                s = math.sqrt(d)
                self.rect(int(round(cx - s)), y, int(round(cx + s)), y, c)

    def convex(self, pts, c):
        """Fill a convex polygon given as pixel points."""
        ys = [y for _, y in pts]
        for y in range(int(min(ys)), int(max(ys)) + 1):
            xs = []
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                if (y0 <= y < y1) or (y1 <= y < y0):
                    xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
            if len(xs) >= 2:
                self.rect(int(round(min(xs))), y, int(round(max(xs))), y, c)

    def ring(self, cx, cy, r, c, width=2):
        for k in range(120):
            a = 2 * math.pi * k / 120
            for dr in range(width):
                self.px(int(cx + (r - dr) * math.cos(a)), int(cy + (r - dr) * math.sin(a)), c)

    def line(self, x0, y0, x1, y1, c):
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err = dx + dy
        while True:
            self.px(x0, y0, c)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy


class View:
    """World (metres, y up) to pixels."""

    def __init__(self, hx, hy, max_w=960, max_h=640, margin=24):
        self.s = min((max_w - 2 * margin) / (2 * hx), (max_h - 2 * margin) / (2 * hy))
        self.m = margin
        self.w = int(2 * hx * self.s) + 2 * margin
        self.h = int(2 * hy * self.s) + 2 * margin
        self.w += self.w % 2
        self.h += self.h % 2
        self.hx, self.hy = hx, hy

    def p(self, x, y):
        return self.m + (x + self.hx) * self.s, self.m + (self.hy - y) * self.s


def outline(spec):
    """Local convex pieces (metres, x right / y up) of an obstacle outline, or None for a circle."""
    kind, size, yaw = spec["shape"], spec["size"], spec.get("yaw", 0.0)
    if kind == "circle":
        return None
    c, s = math.cos(yaw), math.sin(yaw)
    rot = lambda pts: [(x * c - y * s, x * s + y * c) for x, y in pts]
    box = lambda cx, cy, hx, hy: [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]
    if kind == "square":
        return [rot(box(0, 0, size[0], size[0]))]
    if kind == "rect":
        return [rot(box(0, 0, size[0], size[1]))]
    if kind == "triangle":
        return [[(size[0] * math.cos(yaw + k * 2 * math.pi / 3), size[0] * math.sin(yaw + k * 2 * math.pi / 3))
                 for k in range(3)]]
    a, t = size
    if kind == "lshape":
        return [rot(box(0, -a + t, a, t)), rot(box(a - t, 0, t, a))]
    return [rot(box(0, 0, a, t)), rot(box(0, 0, t, a))]            # cross


def background(view, meta):
    c = Canvas(view.w, view.h)
    x0, y0 = view.p(-view.hx, view.hy)
    x1, y1 = view.p(view.hx, -view.hy)
    c.rect(int(x0), int(y0), int(x1), int(y1), (30, 33, 41))
    for k in range(-int(view.hx), int(view.hx) + 1):          # 1 m grid
        gx, _ = view.p(k, 0)
        c.rect(int(gx), int(y0), int(gx), int(y1), GRID)
    for k in range(-int(view.hy), int(view.hy) + 1):
        _, gy = view.p(0, k)
        c.rect(int(x0), int(gy), int(x1), int(gy), GRID)
    for a, b, d, e in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        for o in (-1, 0, 1):
            c.line(a + o, b + o, d + o, e + o, WALL)
    sx, sy = view.p(*meta["start"][:2])
    c.ring(sx, sy, 7, START)
    gx, gy = view.p(*meta["goal"])
    c.ring(gx, gy, 0.25 * view.s, GOAL, 3)                      # success radius
    c.disc(gx, gy, 4, GOAL)
    return c.buf


def frame(view, base, meta, rows, i, trail_every=1):
    c = Canvas(view.w, view.h, base)
    row = rows[i]
    tr = row["truth"]
    # lidar rays from the true pose
    x, y, th = tr["pose"]
    rx, ry = view.p(x, y)
    for ang, d in zip(meta["lidar_angles_rad"], row["input"].get("lidar") or []):
        if d < 7.9:
            ex, ey = view.p(x + d * math.cos(th + ang), y + d * math.sin(th + ang))
            c.line(rx, ry, ex, ey, LIDAR)
    # path so far
    pts = [view.p(r["truth"]["pose"][0], r["truth"]["pose"][1]) for r in rows[:i + 1:trail_every]]
    for a, b in zip(pts, pts[1:]):
        c.line(a[0], a[1], b[0], b[1], TRAIL)
    # obstacles (true outlines when the episode has them, else squares / circles)
    specs = meta.get("obstacles", [])
    for k, o in enumerate(row["truth"].get("obstacles", [])):
        ox, oy, vx, vy, r = o[:5]
        px, py = view.p(ox, oy)
        moving = vx != 0 or vy != 0 or (k < len(specs) and specs[k].get("type") == "moving")
        spec = specs[k] if k < len(specs) and "shape" in specs[k] else (
            {"shape": "circle", "size": [r]} if moving else {"shape": "square", "size": [r / math.sqrt(2)]})
        pieces = outline(spec)
        color = MOVING if moving else STATIC
        if pieces is None:
            c.disc(px, py, spec["size"][0] * view.s, color)
        else:
            for piece in pieces:
                c.convex([(px + x * view.s, py - y * view.s) for x, y in piece], color)
        if moving:
            c.line(px, py, px + vx * view.s, py - vy * view.s, (255, 220, 200))
    # odometry estimate
    ox, oy = view.p(*row["input"]["odom_pose"][:2])
    c.ring(ox, oy, 5, ODOM, 2)
    # robot
    c.disc(rx, ry, 0.18 * view.s, ROBOT)
    c.line(rx, ry, rx + 0.3 * view.s * math.cos(th), ry - 0.3 * view.s * math.sin(th), (255, 255, 255))
    return c.buf


# ------------------------------------------------------------ fetch + render
def fetch(ds, scenario, workdir):
    """Pull one successful episode of `scenario` out of the dataset tar in Drive."""
    man = subprocess.run(["rclone", "cat", f"{REMOTE}/{ds}.manifest.csv"], capture_output=True, text=True).stdout
    rows = list(csv.DictReader(man.splitlines()))
    ok = [r for r in rows if r["scenario"] == scenario and r["outcome"] == "success"]
    if not ok:
        ok = [r for r in rows if r["outcome"] == "success"]
    if not ok:
        return None
    def span(r):                                  # straight-line start-to-goal distance
        sx, sy = map(float, r["start"].split()[:2])
        gx, gy = map(float, r["goal"].split())
        return math.hypot(gx - sx, gy - sy)
    pick = max(ok, key=span)
    base = pick["file"][: -len(".jsonl.gz")]
    members = [f"{ds}/{base}.jsonl.gz", f"{ds}/{base}.meta.json"]
    src = subprocess.Popen(["rclone", "cat", f"{REMOTE}/{ds}.tar"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    subprocess.run(["tar", "-x", "--occurrence=1", "-C", workdir, "-f", "-", *members], stdin=src.stdout,
                   stderr=subprocess.DEVNULL)
    src.kill()
    return os.path.join(workdir, members[0]), os.path.join(workdir, members[1]), pick


def render(job):
    ds, gz, meta_path, pick, out, speed = job
    meta = json.load(open(meta_path))
    rows = [json.loads(l) for l in gzip.open(gz, "rt")]
    hx, hy = meta["arena_half_size"]
    view = View(hx, hy)
    base = background(view, meta)
    fps = int(round(speed / meta["dt"]))
    title = (f"{ds}  |  {meta['scenario']} seed {meta['seed']}  |  {meta['outcome']}  |  "
             f"arena {2 * hx:.0f}x{2 * hy:.0f} m  |  {speed:g}x")
    txt = os.path.join(os.path.dirname(gz), "title.txt")
    open(txt, "w").write(title)
    vf = (f"drawtext=textfile={txt}:fontcolor=white:fontsize=16:x=12:y=4,"
          f"drawtext=text='t=%{{eif\\:n*{meta['dt']}\\:d}} s':fontcolor=white:fontsize=16:x=w-90:y=4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{view.w}x{view.h}",
           "-r", str(fps), "-i", "-", "-vf", vf, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "23", out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(len(rows)):
        ff.stdin.write(frame(view, base, meta, rows, i))
    for _ in range(fps):                                     # hold last frame for 1 s
        ff.stdin.write(frame(view, base, meta, rows, len(rows) - 1))
    ff.stdin.close()
    ff.wait()
    return ds, out, meta["outcome"], len(rows)


def datasets_in_drive():
    ls = subprocess.run(["rclone", "lsf", REMOTE], capture_output=True, text=True).stdout.split()
    return sorted(n[:-4] for n in ls if n.endswith(".tar"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="dataset names, e.g. static_vfh moving_orca_varied")
    ap.add_argument("--scenario", help="scenario to show (default crowded / moving_crowded)")
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(HERE, "visualizations"))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = a.only or datasets_in_drive()
    print(f"{len(names)} datasets")
    tmp = tempfile.mkdtemp(prefix="vis_")
    jobs = []
    with ProcessPoolExecutor(a.workers) as pool:
        futs = []
        for ds in names:                                       # download one at a time, render in parallel
            sc = a.scenario or ("moving_crowded" if ds.startswith("moving") else "crowded")
            wd = os.path.join(tmp, ds)
            os.makedirs(wd)
            got = fetch(ds, sc, wd)
            if not got:
                print("skip", ds)
                continue
            out = os.path.join(a.out, f"{ds}.mp4")
            futs.append(pool.submit(render, (ds, got[0], got[1], got[2], out, a.speed)))
            print("fetched", ds, got[2]["scenario"], got[2]["seed"], flush=True)
        for f in futs:
            ds, out, outcome, n = f.result()
            print(f"done {ds}: {n} steps, {outcome} -> {out}", flush=True)


if __name__ == "__main__":
    main()
