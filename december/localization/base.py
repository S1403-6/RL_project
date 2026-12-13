class Localizer:
    """Estimates pose (x, y, yaw) from sensor data only."""

    def update(self, dt, **readings):
        raise NotImplementedError
