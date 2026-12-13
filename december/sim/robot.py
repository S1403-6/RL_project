"""Differential-drive robot. Accepts (v, w) commands from any controller."""
import os
import pybullet as p
import config as cfg

URDF = os.path.join(os.path.dirname(__file__), "robot.urdf")


class Robot:
    def __init__(self, world, pose=cfg.START):
        self.client = world.client
        x, y, yaw = pose
        self.body = p.loadURDF(URDF, [x, y, cfg.WHEEL_RADIUS],
                               p.getQuaternionFromEuler([0, 0, yaw]),
                               physicsClientId=self.client)
        joints = {p.getJointInfo(self.body, i, physicsClientId=self.client)[1].decode(): i
                  for i in range(p.getNumJoints(self.body, physicsClientId=self.client))}
        self.left = joints["left_wheel_joint"]
        self.right = joints["right_wheel_joint"]
        # casters (part of the base link) slide freely
        p.changeDynamics(self.body, -1, lateralFriction=0.0, physicsClientId=self.client)
        for j in (self.left, self.right):
            p.changeDynamics(self.body, j, lateralFriction=1.0, physicsClientId=self.client)

    def drive(self, v, w):
        v = max(-cfg.MAX_V, min(cfg.MAX_V, v))
        w = max(-cfg.MAX_W, min(cfg.MAX_W, w))
        for joint, side in ((self.left, -1), (self.right, 1)):
            speed = (v + side * w * cfg.WHEEL_BASE / 2) / cfg.WHEEL_RADIUS
            p.setJointMotorControl2(self.body, joint, p.VELOCITY_CONTROL,
                                    targetVelocity=speed, force=5.0,
                                    physicsClientId=self.client)

    def true_pose(self):
        """Ground truth. For evaluation only, never for control."""
        pos, orn = p.getBasePositionAndOrientation(self.body, physicsClientId=self.client)
        return pos[0], pos[1], p.getEulerFromQuaternion(orn)[2]
