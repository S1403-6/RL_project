"""Human experts: the person decides where the robot goes (PyBullet window must be focused).

KeyboardDriver  arrow keys or WASD drive the robot directly. Up/Down change the speed
                target, Left/Right turn, Space brakes. Speed and turn rate ramp smoothly.
WaypointDriver  left-click on the floor to drop waypoints; a simple tracker drives to them
                in order (it does not avoid obstacles, you plan the route). Press U to
                undo the last waypoint, C to clear.

Both are listed in controllers.HUMAN (not in CONTROLLERS, so benchmarks skip them) and run
through data/teleop.py. Input is read through _keys() / _clicks() so tests can replace them.
"""
import math
import pybullet as p
import config as cfg
from controllers.base import Controller
from controllers.common import clamp, wrap

ACCEL_V, ACCEL_W = 1.6, 6.0          # how fast the command may change (m/s^2, rad/s^2)
DOWN = p.KEY_IS_DOWN


def floor_point(view, proj, width, height, mx, my):
    """Unproject a pixel through PyBullet's column-major view/projection matrices onto z = 0."""
    right, up, back = (view[0], view[4], view[8]), (view[1], view[5], view[9]), (view[2], view[6], view[10])
    # eye position = -R^T t, with t the translation column of the view matrix
    t = (view[12], view[13], view[14])
    eye = [-(right[i] * t[0] + up[i] * t[1] + back[i] * t[2]) for i in range(3)]
    nx, ny = 2 * mx / width - 1, 1 - 2 * my / height
    d = [-back[i] + nx / proj[0] * right[i] + ny / proj[5] * up[i] for i in range(3)]
    if d[2] >= -1e-9:
        return None
    k = -eye[2] / d[2]
    return eye[0] + k * d[0], eye[1] + k * d[1]


class _Human(Controller):
    help = ""

    def bind(self, world, goal, start):
        """Called once per episode with the live simulation (window, camera, labels)."""
        self.world, self.goal, self.start = world, goal, start
        self.client = world.client
        if world.gui:
            scale = max(cfg.ARENA_HALF_X / 5, cfg.ARENA_HALF_Y / 4)
            p.resetDebugVisualizerCamera(9 * scale, 0, -89, [0, 0, 0], physicsClientId=self.client)
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0, physicsClientId=self.client)
            p.addUserDebugText(self.help, [-cfg.ARENA_HALF_X, cfg.ARENA_HALF_Y + 0.5, 0.01],
                               textColorRGB=[1, 1, 1], textSize=1.3, physicsClientId=self.client)

    def reset(self):
        self.v = self.w = 0.0

    def _keys(self):
        return p.getKeyboardEvents(physicsClientId=self.client)

    def _clicks(self):
        return p.getMouseEvents(physicsClientId=self.client)

    def _ramp(self, v, w, dt):
        self.v += clamp(v - self.v, -ACCEL_V * dt, ACCEL_V * dt)
        self.w += clamp(w - self.w, -ACCEL_W * dt, ACCEL_W * dt)
        return self.v, self.w


class KeyboardDriver(_Human):
    help = "Arrows/WASD drive, Space brakes. Reach the green square."

    def act(self, obs):
        keys = self._keys()
        down = lambda *ks: any(keys.get(k, 0) & DOWN for k in ks)
        fwd = down(p.B3G_UP_ARROW, ord("w")) - down(p.B3G_DOWN_ARROW, ord("s"))
        turn = down(p.B3G_LEFT_ARROW, ord("a")) - down(p.B3G_RIGHT_ARROW, ord("d"))
        if down(ord(" ")):
            self.v = self.w = 0.0
            return 0.0, 0.0
        return self._ramp(fwd * cfg.MAX_V if fwd > 0 else 0.5 * fwd * cfg.MAX_V,
                          turn * 0.8 * cfg.MAX_W, obs.dt)


class WaypointDriver(_Human):
    help = "Left-click to add waypoints (U undo, C clear). Reach the green square."
    REACHED = 0.15

    def reset(self):
        super().reset()
        self.points, self.lines = [], []

    def _floor_point(self, mx, my):
        """Screen click -> point on the floor (z = 0), or None if it misses."""
        width, height, view, proj = p.getDebugVisualizerCamera(physicsClientId=self.client)[:4]
        return floor_point(view, proj, width, height, mx, my)

    def _redraw(self):
        for i in self.lines:
            p.removeUserDebugItem(i, physicsClientId=self.client)
        chain = [self.start[:2]] + self.points
        self.lines = [p.addUserDebugLine([a[0], a[1], 0.03], [b[0], b[1], 0.03], [1, 0.4, 0.8], 3,
                                         physicsClientId=self.client) for a, b in zip(chain, chain[1:])]

    def _handle_input(self):
        changed = False
        for e in self._clicks():
            if e[0] == 2 and e[3] == 0 and e[4] & p.KEY_WAS_TRIGGERED:     # left button pressed
                point = self._floor_point(e[1], e[2])
                if point and abs(point[0]) < cfg.ARENA_HALF_X and abs(point[1]) < cfg.ARENA_HALF_Y:
                    self.points.append(point)
                    changed = True
        keys = self._keys()
        if keys.get(ord("u"), 0) & p.KEY_WAS_TRIGGERED and self.points:
            self.points.pop()
            changed = True
        if keys.get(ord("c"), 0) & p.KEY_WAS_TRIGGERED and self.points:
            self.points.clear()
            changed = True
        if changed and self.world.gui:
            self._redraw()

    def act(self, obs):
        self._handle_input()
        x, y, yaw = obs.pose
        while self.points and math.hypot(self.points[0][0] - x, self.points[0][1] - y) < self.REACHED \
                and len(self.points) > 1:
            self.points.pop(0)
            self._redraw() if self.world.gui else None
        if not self.points:
            return self._ramp(0.0, 0.0, obs.dt)
        tx, ty = self.points[0]
        distance = math.hypot(tx - x, ty - y)
        if distance < self.REACHED:
            self.points.pop(0)
            return self._ramp(0.0, 0.0, obs.dt)
        error = wrap(math.atan2(ty - y, tx - x) - yaw)
        v = cfg.MAX_V * max(0.0, math.cos(error)) ** 2 * min(1.0, distance / 0.5 + 0.3)
        return self._ramp(v, clamp(2.5 * error, -cfg.MAX_W, cfg.MAX_W), obs.dt)
