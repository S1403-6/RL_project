"""What the policy gets to see. Each setup is a list of input groups.

Every setup also gets "goal": distance and bearing to the goal from odometry.
"""
import base64
from sensors.encoder import WheelEncoder
from sensors.imu import IMU
from sensors.lidar import Lidar
from sensors.camera import Camera, NEAR, FAR

SETUPS = {
    "lidar":             ["lidar"],
    "lidar_encoder":     ["lidar", "encoder"],
    "lidar_imu_encoder": ["lidar", "imu", "encoder"],
    "camera":            ["camera"],
    "camera_imu_encoder": ["camera", "imu", "encoder"],
    "all":               ["lidar", "camera", "imu", "encoder"],
}


def depth_values(image):
    """PyBullet returns flat or nested tuples depending on how it was built."""
    for item in image:
        if isinstance(item, (tuple, list)):
            yield from item
        else:
            yield item


class SensorSuite:
    """Builds the sensors once and reads them every control step.

    Encoder, IMU and lidar are always needed (odometry and the controllers);
    only the groups in the chosen setup are written to the dataset.
    """

    def __init__(self, robot, setup, seed, classes=None):
        """classes: {body id: class} for the segmentation image."""
        self.classes = classes or {}
        self.groups = SETUPS[setup]
        self.encoder = WheelEncoder(robot)
        self.imu = IMU(robot, seed=seed)
        self.lidar = Lidar(robot, seed=seed + 1)
        self.camera = Camera(robot, width=64, height=48) if "camera" in self.groups else None

    def read(self):
        raw = {"encoder": self.encoder.read(), "imu": self.imu.read(), "lidar": self.lidar.read()}
        if self.camera:
            raw["camera"] = self.camera.read_full()
        return raw

    def record(self, raw):
        out = {}
        if "lidar" in self.groups:
            out["lidar"] = [round(d, 3) for _, d in raw["lidar"]]
        if "imu" in self.groups:
            out["imu"] = [round(v, 4) for v in (*raw["imu"]["gyro"], *raw["imu"]["accel"])]
        if "encoder" in self.groups:
            out["encoder"] = list(raw["encoder"])
        if "camera" in self.groups:
            width, height, rgba, depth, seg = raw["camera"]
            rgb = bytes(int(rgba[i + c]) for i in range(0, width * height * 4, 4) for c in range(3))
            out["camera"] = base64.b64encode(rgb).decode()   # 64x48x3 bytes
            metres = (FAR * NEAR / (FAR - (FAR - NEAR) * float(d)) for d in depth_values(depth))
            out["depth"] = base64.b64encode(bytes(min(255, int(m / 8.0 * 255)) for m in metres)).decode()
            out["segmentation"] = base64.b64encode(
                bytes(self.classes.get(int(b), 0) for b in depth_values(seg))).decode()
        return out
