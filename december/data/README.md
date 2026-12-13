# Expert data for GAIL / AIRL

A ground robot drives from a random start to a random goal among obstacles in PyBullet.
One controller is the expert for each dataset; experts are never mixed.

## What we have and where

| Place | Contents |
|---|---|
| Google Drive `rl/gail_airl/` | finished datasets, **once rclone is set up** (see below) |
| `data/datasets/` | datasets being made, or waiting to be uploaded |
| `data/progress.csv` | finished datasets and their successful step counts |
| `data/collect.log`, `data/collect_varied.log` | run logs with success/collision/timeout counts per scenario |
| Drive `rl/straight_log_2026-12-08_2341.csv` | one early straight-line sensor log (not training data) |

Each dataset is a `<name>.tar` plus `<name>.manifest.csv` (one row per episode: scenario,
seed, outcome, steps, start, goal, true final distance to goal). Inside the tar:

    <name>/manifest.csv
    <name>/all/<controller>/<scenario>_<seed>.jsonl.gz     one line per time step
    <name>/all/<controller>/<scenario>_<seed>.meta.json    setup of that episode

## Sensor-only experts (second folder)

`rl/gail_airl/` above holds the **privileged** experts: most controllers are given the exact
position and velocity of every obstacle from the simulator, which a policy never sees.
`rl/gail_airl_sensor/` holds the same worlds (same scenario and seed) with the controller
getting only the lidar scan and the odometry pose. `perception/lidar_tracker.py` turns the scan
into obstacle estimates (clusters, tracks and a velocity fit). Measured against the truth:
about 0.2 m position error and 0.25 m/s velocity error, 70-95% of nearby obstacles found.
Test success rates were close to the privileged versions (DWA fell from 23 to 16 of 24).
Differences from the privileged data: meta has `expert_input: sensors`, each step has an
`estimate` field (what the controller was given), and some episodes fail where the exact
version would not. Local folder `data/datasets_sensor/`, progress in `data/progress_sensor.csv`.
The arena size is still a known constant for the controllers (wall limits); VFH and follow-gap
use nothing else, so their datasets above are already sensor-only and are not repeated.

    ../../.venv/bin/python -m data.collect --sensor-only --envs static moving intercept [--varied]

## Datasets

13 experts x 3 environments x 2 batches = 78 datasets, aiming at 70,000 steps from
successful episodes each. The `intercept` datasets were added last (see Scenarios).

| Batch | Names | Arena | Time limit |
|---|---|---|---|
| Standard | `static_<expert>`, `moving_<expert>`, `intercept_<expert>` | 10 x 8 m | 60 s |
| Varied | `static_<expert>_varied`, `moving_<expert>_varied` (and `intercept_<expert>_varied`) | 6 x 5 to 16 x 12 m, same obstacle density | 30-150 s, longer in bigger arenas |

A dataset can end below 70,000 when its expert keeps failing a scenario (for example
ORCA and MPPI in `u_trap`). `progress.csv` has the real count.

## Experts

| Name | Method | Obstacle information it uses |
|---|---|---|
| vfh | vector field histogram | lidar |
| follow_gap | follow the gap | lidar |
| sfc_mpc | safe-corridor MPC | lidar |
| potential_field | attraction/repulsion | exact positions |
| dwa | dynamic window | exact positions and velocities |
| cbf | CBF-QP filter on a Lyapunov goal controller | exact positions and velocities |
| vo, rvo, hrvo | velocity obstacles | exact positions and velocities |
| orca | ORCA, robot takes all the avoiding | exact positions and velocities |
| mpc | linear MPC | exact positions and velocities |
| nmpc | nonlinear MPC | exact positions and velocities |
| mppi | sampling MPC | exact positions and velocities |

These are simplified pure-Python versions (`controllers/`). All steer by the odometry
estimate, not the true pose.

## Scenarios

| Static | Share | | Moving | Share |
|---|---|---|---|---|
| empty | 5% | | moving_sparse (1-3 obstacles) | 15% |
| sparse (2-4) | 15% | | moving_crowded (8-12) | 20% |
| medium (5-8) | 20% | | moving_slow (0.05-0.25 m/s) | 10% |
| crowded (10-16) | 25% | | moving_fast (0.45-0.75 m/s) | 15% |
| clustered | 15% | | crossing the route | 15% |
| barrier with a gap | 15% | | head_on | 10% |
| u_trap | 5% | | mixed (static + moving) | 15% |

Counts are for the 10 x 8 m arena. Start, goal, heading, route length, obstacle count,
size, position and speed are random. Static layouts always have a path to the goal.
Moving obstacles keep a constant speed, bounce off walls and ignore the robot.
The same scenario and seed give the same world for every expert.

### `intercept` environment: obstacles on the route

Every scenario here has an obstacle on the straight start-to-goal line, so the controller
has to avoid something (about 95-100% of worlds; the share is checked by a script).
Moving obstacles are aimed at the route and timed to reach it when the robot does.
Shapes are mixed: circle, square, rectangle (long and thin), triangle, L-shape, cross,
with bounding radii of about 0.1-0.6 m. Controllers get each obstacle as a bounding circle
(x, y, vx, vy, r); the lidar and collisions use the real outline, which is saved in
`meta.json` (`shape`, `size`, `yaw` per obstacle). Moving obstacles keep their orientation.

| Obstacles | Scenario | Share |
|---|---|---|
| moving only | intercept_cross (2-4 cut across) | 10% |
| | intercept_head_on (1-3 coming at the robot) | 8% |
| | intercept_swarm (5-8 from all directions) | 10% |
| | intercept_big_slow (big, 0.05-0.25 m/s) | 7% |
| | intercept_fast (small, 0.6-0.95 m/s) | 8% |
| static only | path_static_few (1-3 on the route) | 10% |
| | path_static_dense (6-9 around the route) | 12% |
| | path_barrier (wall across the route, gap off the line) | 10% |
| both | path_both (1-2 static + 2-3 moving) | 15% |
| | path_both_dense (about 5 static + 3-5 moving) | 10% |

Start and goal: 60% far apart (6 m or more, across the arena), 25% medium (3-6 m),
15% close (1.5-3 m). The older `static` and `moving` scenarios keep their own mix.

## Robot and sensors

| Item | Setup |
|---|---|
| Robot | two-wheel differential drive, wheel radius 0.08 m, wheel base 0.36 m |
| Limits | v up to 0.8 m/s, w up to 2.0 rad/s |
| Rates | physics 240 Hz, control and logging 20 Hz |
| Goal reached | estimated position within 0.25 m |
| Lidar | 72 beams over 360 deg, 0.25-8 m, 1 cm noise |
| IMU | 3-axis gyro (noise 0.01, bias 0.002 rad/s) and accelerometer (noise 0.05, bias 0.02 m/s^2) |
| Wheel encoders | 1024 ticks per turn |
| Camera | 64 x 48, 90 deg, with depth and segmentation |
| Position estimate | wheel encoders + gyro, no correction (drifts) |

## Stored per step

| Key | Contents |
|---|---|
| input | goal (distance, bearing), prev_action, odom_pose, lidar, imu, encoder (ticks since last step), camera (base64 RGB), depth (uint8, 0-8 m), segmentation (0 floor, 1 wall, 2 static, 3 moving) |
| output | expert v, w, and rates dv, dw |
| truth | pose, velocity, wheels, goal_distance, clearance, obstacles (x, y, vx, vy, r) |
| transition | progress, clearance, collision, success, done, timeout |
| compute_ms | expert's computing time |

The last row of an episode also has `next_input`; elsewhere next_obs is the next row.

## Using it for training

- Expert data: only episodes with outcome `success`. Collisions and timeouts are kept as
  negative examples. A timeout means the robot was stuck, or drift stopped it registering the goal.
- Policy inputs come from `input` only. `truth` is for evaluation.
- Every episode stores all sensors. Sensor setups are column subsets (`sensor_setups.py`):
  1 sensor: lidar, camera; 2: lidar_encoder; 3: lidar_imu_encoder, camera_imu_encoder.
  `data/sensor_slice.py` (`episode_rows(path, setup)`) does the slicing; the expert's actions
  do not depend on the setup, so nothing is lost by slicing.
- Most experts see obstacle positions the policy does not, so stack a few past steps.
- Keep seeds 100000 and above for testing.

## Making data

Run from `december/`:

    ../../.venv/bin/python -m data.collect             # standard batch, resumes
    ../../.venv/bin/python -m data.collect --varied    # varied batch, resumes
    ../../.venv/bin/python -m data.collect --envs intercept            # obstacles on the route
    ../../.venv/bin/python -m data.collect --envs intercept --varied
    ../../.venv/bin/python -m data.teleop --mode keyboard --scenario path_both   # a person drives (data/human_datasets/)
    ../../.venv/bin/python -m data.generate --controllers dwa --scenarios crowded --episodes 1 --gui

To regenerate a dataset, delete its line in `progress.csv`.

## Google Drive upload (once, in a normal terminal)

    sudo apt install rclone
    rclone config create gdrive drive scope=drive

Finished files are then moved to `rl/gail_airl/` and removed locally after a verified
transfer. If files are still waiting at the end, run `data.collect` once more.
