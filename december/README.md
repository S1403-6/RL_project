# Ground robot obstacle avoidance

Run from this folder:

    ../../.venv/bin/python -m demos.obstacles_demo
    ../../.venv/bin/python -m demos.odometry_demo
    ../../.venv/bin/python -m demos.lidar_demo
    ../../.venv/bin/python -m demos.imu_demo
    ../../.venv/bin/python -m demos.straight_demo   # add --record for video
    ../../.venv/bin/python -m demos.camera_demo
    ../../.venv/bin/python -m demos.controller_demo

Add `--headless` to run without the window.

| Folder | Contents | To extend, subclass |
|---|---|---|
| sim/ | arena and robot | |
| sensors/ | encoder, IMU, lidar, camera | `Sensor.read()` |
| obstacles/ | static, moving | `ObstacleSet.spawn()/update()` |
| localization/ | wheel + gyro odometry | `Localizer.update()` |
| controllers/ | 16 controllers, listed in `controllers/__init__.py` | `Controller.act(obs)` |

## Controllers and data

Controllers receive exact obstacle positions and velocities (no tracker yet).
Data generation for GAIL / AIRL is described in `data/README.md`.
