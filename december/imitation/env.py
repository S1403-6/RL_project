"""The simulator as a step loop, with the same sensing pipeline as data generation."""
import math
import config as cfg
import data.generate as generate
from data import worlds
from data.collect_samesize import Sensors, EKF
from data.scenarios import set_arena
from controllers.base import Observation
from controllers.common import clamp, clearance
from controllers.lyapunov_memoryless import features_from
from perception import LidarObstacleTracker
from sim.world import World
from sim.robot import Robot

MAX_STEPS = int(60 / cfg.CONTROL_DT)


class Env:
    world = None

    def reset(self, scenario, seed):
        """-> features (the policy_input dict)"""
        if self.world:
            self.world.close()
        set_arena()
        start, self.goal, self.sets = worlds.build(scenario, seed)
        self.world = World(gui=False)
        self.robot = Robot(self.world, pose=start)
        for s in self.sets:
            s.spawn(self.world)
        self.world.step(120)
        self.sensors = Sensors(self.robot, "lidar_imu_encoder", seed)
        self.odom = EKF(start=self.robot.true_pose())
        self.pose = (self.odom.x, self.odom.y, self.odom.yaw)
        self.tracker = LidarObstacleTracker()
        self.raw, self.steps, self.path = self.sensors.read(), 0, 0.0
        # for scoring only (true positions, never given to the model)
        self.direct, self.min_clearance = math.dist(start[:2], self.goal), float("inf")
        return self._features()

    def _features(self):
        seen = self.tracker.update(self.raw["lidar"], self.pose, cfg.CONTROL_DT)
        return features_from(Observation(self.pose, self.goal, self.raw["lidar"], seen))

    def step(self, v, w):
        """-> (features, outcome): outcome is None, success, collision or timeout."""
        before = self.robot.true_pose()
        self.robot.drive(clamp(v, -cfg.MAX_V, cfg.MAX_V), clamp(w, -cfg.MAX_W, cfg.MAX_W))
        for s in self.sets:
            s.update(cfg.CONTROL_DT)
        self.world.step()
        self.raw = self.sensors.read()
        self.pose = self.odom.update(cfg.CONTROL_DT, encoder=self.raw["encoder"], gyro=self.raw["imu"]["gyro"][2])
        self.steps += 1
        true = self.robot.true_pose()
        self.path += math.dist(true[:2], before[:2])
        states = [o for s in self.sets for o in s.states()]
        self.min_clearance = min(self.min_clearance, clearance(true[0], true[1], states))
        outcome = None
        if generate.collided(self.world, self.robot):
            outcome = "collision"
        elif math.dist(self.pose[:2], self.goal) < cfg.GOAL_TOLERANCE:
            outcome = "success"
        elif self.steps >= MAX_STEPS:
            outcome = "timeout"
        features = None if outcome in ("collision", "success") else self._features()
        if outcome == "timeout":
            features = features or self._features()
        return features, outcome
