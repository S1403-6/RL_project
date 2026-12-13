import random
import pybullet as p
import config as cfg
from sensors.base import Sensor

GRAVITY = 9.81


class IMU(Sensor):
    """6-axis IMU in the robot frame (x forward, y left, z up).

    read() -> {"gyro": (wx, wy, wz) rad/s, "accel": (ax, ay, az) m/s^2}
    At rest accel is about (0, 0, +9.81), like a real accelerometer.
    Call read() once every `dt` seconds.
    """

    def __init__(self, robot, dt=cfg.CONTROL_DT, gyro_noise=0.01, gyro_bias=0.002,
                 accel_noise=0.05, accel_bias=0.02, seed=None):
        super().__init__(robot)
        self.dt = dt
        self.gyro_noise, self.gyro_bias = gyro_noise, gyro_bias
        self.accel_noise, self.accel_bias = accel_noise, accel_bias
        self.rng = random.Random(seed)
        self.previous_velocity = self._velocity()[0]

    def _velocity(self):
        return p.getBaseVelocity(self.robot.body, physicsClientId=self.client)

    def _noisy(self, values, noise, bias):
        return tuple(v + bias + self.rng.gauss(0, noise) for v in values)

    def read(self):
        linear, angular = self._velocity()
        accel = [(now - before) / self.dt for now, before in zip(linear, self.previous_velocity)]
        accel[2] += GRAVITY
        self.previous_velocity = linear
        _, orn = p.getBasePositionAndOrientation(self.robot.body, physicsClientId=self.client)
        m = p.getMatrixFromQuaternion(orn)  # row-major, robot -> world

        def to_robot(v):
            return [sum(m[3 * row + col] * v[row] for row in range(3)) for col in range(3)]

        return {"gyro": self._noisy(to_robot(angular), self.gyro_noise, self.gyro_bias),
                "accel": self._noisy(to_robot(accel), self.accel_noise, self.accel_bias)}
