import math
import pybullet as p
from sensors.base import Sensor


NEAR, FAR = 0.02, 20.0


class Camera(Sensor):
    """Forward-facing RGB camera. read() -> (width, height, rgba_pixels)."""

    def __init__(self, robot, width=160, height=120, fov=90):
        super().__init__(robot)
        self.width, self.height, self.fov = width, height, fov

    def read(self):
        width, height, rgba, _, _ = self.read_full()
        return width, height, rgba

    def read_full(self):
        """-> (width, height, rgba, depth buffer 0..1, body id per pixel)"""
        pos, orn = p.getBasePositionAndOrientation(self.robot.body, physicsClientId=self.client)
        yaw = p.getEulerFromQuaternion(orn)[2]
        c, s = math.cos(yaw), math.sin(yaw)
        eye = [pos[0] + 0.22 * c, pos[1] + 0.22 * s, pos[2] + 0.1]
        view = p.computeViewMatrix(eye, [eye[0] + c, eye[1] + s, eye[2]], [0, 0, 1])
        proj = p.computeProjectionMatrixFOV(self.fov, self.width / self.height, NEAR, FAR)
        image = p.getCameraImage(self.width, self.height, view, proj, physicsClientId=self.client)
        return self.width, self.height, image[2], image[3], image[4]
