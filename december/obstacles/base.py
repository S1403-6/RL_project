class ObstacleSet:
    """Interface for static and dynamic obstacles."""

    def spawn(self, world):
        raise NotImplementedError

    def update(self, dt):
        """Called every control step. Static obstacles do nothing."""

    def states(self):
        """[(x, y, vx, vy, radius)] (exact values, not sensed)."""
        raise NotImplementedError
