from dataclasses import dataclass, field
import config as cfg


@dataclass
class Observation:
    pose: tuple                    # (x, y, yaw), the odometry estimate
    goal: tuple                    # (x, y)
    scan: list = field(default_factory=list)       # lidar [(angle, dist)]
    obstacles: list = field(default_factory=list)  # exact [(x, y, vx, vy, radius)]
    dt: float = cfg.CONTROL_DT


class Controller:
    """act(obs) -> (v, w). Controllers may keep memory; reset() between runs."""

    def reset(self):
        pass

    def act(self, obs):
        raise NotImplementedError
