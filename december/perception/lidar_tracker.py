"""Estimate obstacles (x, y, vx, vy, r) from lidar scans and the odometry pose only.

Nothing from the simulator is used. Per scan:
  1. beams that hit something become points in the odometry frame;
  2. points on the arena walls are dropped (the arena size is a known map constant, the
     lidar shows the walls anyway);
  3. neighbouring points are clustered; each cluster becomes a circle (centre pushed behind
     the visible surface, radius from the cluster's width);
  4. circles are matched to tracks from earlier scans; velocity is a straight-line fit of the
     track's recent positions, with a dead band so that viewpoint changes do not make static
     obstacles look like they move;
  5. a track that is briefly lost (occluded) keeps being predicted for a short while.
"""
import math
import config as cfg

MAX_RANGE = 8.0
BEAM = 2 * math.pi / 72
WALL_BAND = 0.2          # points this close to a wall are the wall
GATE = 0.6               # largest jump between scans that still counts as the same obstacle
HISTORY = 8              # scans used for the velocity fit
DEAD_BAND = 0.12         # m/s, below this a track is treated as static
KEEP_LOST = 10           # scans a track survives without a detection


class Track:
    def __init__(self, x, y, r, t):
        self.x, self.y, self.r = x, y, r
        self.vx = self.vy = 0.0
        self.history = [(t, x, y)]
        self.lost = 0

    def fit_velocity(self):
        if len(self.history) < 4:
            return
        ts = [h[0] for h in self.history]
        t0 = sum(ts) / len(ts)
        den = sum((t - t0) ** 2 for t in ts)
        if den < 1e-9:
            return
        vx = sum((t - t0) * h[1] for t, h in zip(ts, self.history)) / den
        vy = sum((t - t0) * h[2] for t, h in zip(ts, self.history)) / den
        self.vx, self.vy = (vx, vy) if math.hypot(vx, vy) > DEAD_BAND else (0.0, 0.0)


class LidarObstacleTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tracks, self.time = [], 0.0

    # ------------------------------------------------------------------
    def _points(self, scan, pose):
        x, y, yaw = pose
        pts = []
        for angle, d in scan:
            if d >= MAX_RANGE - 0.15:
                pts.append(None)
                continue
            wx, wy = x + d * math.cos(yaw + angle), y + d * math.sin(yaw + angle)
            wall = (abs(wx) > cfg.ARENA_HALF_X - WALL_BAND) or (abs(wy) > cfg.ARENA_HALF_Y - WALL_BAND)
            pts.append(None if wall else (wx, wy, d))
        return pts

    def _clusters(self, pts):
        n = len(pts)
        start = next((i for i in range(n) if pts[i] is None), None)
        if start is None:
            return [[p for p in pts]]
        order = [pts[(start + k) % n] for k in range(n)]           # begin at a gap: no wrap-around split
        clusters, current = [], []
        for p in order:
            if p is None:
                if current:
                    clusters.append(current)
                current = []
                continue
            if current:
                q = current[-1]
                limit = max(0.3, 1.6 * max(p[2], q[2]) * BEAM)
                if math.hypot(p[0] - q[0], p[1] - q[1]) > limit:
                    clusters.append(current)
                    current = []
            current.append(p)
        if current:
            clusters.append(current)
        return clusters

    def _detections(self, clusters, pose):
        out = []
        for c in clusters:
            xs, ys = [p[0] for p in c], [p[1] for p in c]
            cx, cy, d = sum(xs) / len(c), sum(ys) / len(c), sum(p[2] for p in c) / len(c)
            width = math.hypot(xs[0] - xs[-1], ys[0] - ys[-1])
            if width > 2.0:                 # longer than any single obstacle: not one object
                continue
            r = min(0.8, max(0.12, 0.5 * (width + 0.5 * d * BEAM)))
            ux, uy = cx - pose[0], cy - pose[1]
            norm = math.hypot(ux, uy) or 1.0
            out.append((cx + ux / norm * 0.7 * r, cy + uy / norm * 0.7 * r, r))
        return out

    # ------------------------------------------------------------------
    def update(self, scan, pose, dt):
        """scan: [(angle, distance)], pose: odometry (x, y, yaw) -> [(x, y, vx, vy, r)]"""
        self.time += dt
        detections = self._detections(self._clusters(self._points(scan, pose)), pose)
        pairs = sorted(((math.hypot(t.x - d[0], t.y - d[1]), i, j)
                        for i, t in enumerate(self.tracks) for j, d in enumerate(detections)))
        used_t, used_d = set(), set()
        for dist, i, j in pairs:
            if dist > GATE or i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            t, d = self.tracks[i], detections[j]
            t.x, t.y = 0.5 * t.x + 0.5 * d[0], 0.5 * t.y + 0.5 * d[1]
            t.r = 0.7 * t.r + 0.3 * d[2] if t.r > d[2] else 0.4 * t.r + 0.6 * d[2]
            t.history = (t.history + [(self.time, t.x, t.y)])[-HISTORY:]
            t.fit_velocity()
            t.lost = 0
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.lost += 1
                t.x += t.vx * dt
                t.y += t.vy * dt
        self.tracks = [t for t in self.tracks if t.lost <= KEEP_LOST]
        for j, d in enumerate(detections):
            if j not in used_d:
                self.tracks.append(Track(d[0], d[1], d[2], self.time))
        return [(t.x, t.y, t.vx, t.vy, t.r) for t in self.tracks]
