"""All tunable numbers in one place. Units: metres, seconds, radians."""

SIM_DT = 1.0 / 240.0          # physics step
SUBSTEPS = 12                 # physics steps per control step
CONTROL_DT = SIM_DT * SUBSTEPS  # 20 Hz control loop

ARENA_HALF_X = 5.0
ARENA_HALF_Y = 4.0

START = (-4.0, -3.0, 0.0)     # x, y, yaw
GOAL = (4.0, 3.0)
GOAL_TOLERANCE = 0.25

# Robot (must match sim/robot.urdf)
WHEEL_RADIUS = 0.08
WHEEL_BASE = 0.36             # distance between the two wheels
MAX_V = 0.8                   # m/s
MAX_W = 2.0                   # rad/s
