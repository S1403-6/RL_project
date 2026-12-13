"""CBF on Lyapunov, plus a way out of deadlocks.

If the robot has barely moved for a while, it steers for a temporary point to one side of
the goal direction (still through the CBF filter), then goes back to the real goal.
cbf.py is left unchanged because the collected datasets were made with it.
"""
import math
from dataclasses import replace
from controllers.base import Controller
from controllers.cbf import CBFFilter
from controllers.common import arrived, goal_polar

WINDOW = 3.0         # s: look this far back to decide whether the robot is stuck
MIN_MOVE = 0.25      # m: moving less than this in the window means stuck
ESCAPE_TIME = 4.0    # s
ESCAPE_ANGLE = 1.5   # rad away from the goal direction
ESCAPE_DIST = 1.5    # m


class CBFEscape(Controller):
    def __init__(self):
        self.safe = CBFFilter()
        self.reset()

    def reset(self):
        self.safe.reset()
        self.time, self.history, self.goal = 0.0, [], None
        self.sub_goal, self.until, self.side = None, 0.0, 1

    def act(self, obs):
        if arrived(obs):
            return 0.0, 0.0
        self.time += obs.dt
        x, y, yaw = obs.pose
        if obs.goal != self.goal:
            self.goal, self.history, self.sub_goal = obs.goal, [], None
        if self.sub_goal and (self.time > self.until or math.dist((x, y), self.sub_goal) < 0.4):
            self.sub_goal, self.history = None, []
        self.history.append((self.time, x, y))
        while self.time - self.history[0][0] > WINDOW:
            self.history.pop(0)
        full = self.time - self.history[0][0] > WINDOW - 1.5 * obs.dt
        if full and math.dist(self.history[0][1:], (x, y)) < MIN_MOVE:
            _, error = goal_polar(obs)
            heading = yaw + error + self.side * ESCAPE_ANGLE
            self.sub_goal = (x + ESCAPE_DIST * math.cos(heading), y + ESCAPE_DIST * math.sin(heading))
            self.until, self.history = self.time + ESCAPE_TIME, []
            self.side = -self.side       # try the other side if this one does not help
        if self.sub_goal:
            return self.safe.act(replace(obs, goal=self.sub_goal))
        return self.safe.act(obs)
