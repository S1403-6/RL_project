class Sensor:
    """Every sensor implements read() and returns plain Python data."""

    def __init__(self, robot):
        self.robot = robot
        self.client = robot.client

    def read(self):
        raise NotImplementedError
