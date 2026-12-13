# CLAUDE.md

## What we are trying to do

A two-wheel differential-drive robot in PyBullet drives from a random start to a random goal
among obstacles. We collect demonstrations from a hand-written expert controller and train a
policy to imitate it, comparing **behaviour cloning (BC), GAIL and AIRL**.

GAIL and AIRL share the policy network, PPO, expert data and settings. Only the discriminator
and its reward differ. No hand-written reward is used (`--algo ppo` is a diagnostic only).

Training currently uses `static_samesize_lyapunov_edge` (set by `DATASET` in `imitation/obs.py`).

## Running

Run everything from this folder with `../../.venv/bin/python -m <module>`.

## Layout

| Folder | Contents |
|---|---|
| `sim/`, `sensors/`, `obstacles/` | arena, robot, encoder / IMU / lidar / camera, static and moving obstacles |
| `localization/` | odometry and EKF |
| `perception/` | lidar obstacle tracker |
| `controllers/` | controllers and experts |
| `data/` | world generation, data collection, datasets |
| `imitation/` | BC / GAIL / AIRL training, testing, plots |
| `evaluation/` | benchmark, stress tests, expert replay |
| `demos/`, `results/` | demo scripts and videos |
| `config.py` | all tunable numbers |

To extend: subclass `Sensor.read()`, `ObstacleSet.spawn()/update()`, `Localizer.update()` or
`Controller.act(obs)`.

## Controllers

Registry (`controllers/__init__.py`, `make(name)`):

| Group | Names |
|---|---|
| Goal only, no avoidance | `do_nothing`, `go_to_goal`, `lyapunov` |
| Reactive / filter | `potential_field`, `vfh`, `follow_gap`, `cbf`, `dwa` |
| Velocity obstacles | `vo`, `rvo`, `hrvo`, `orca` |
| Predictive | `mpc`, `sfc_mpc`, `nmpc`, `mppi` |
| Human (`data/teleop.py`) | `human_keyboard`, `human_waypoints` |

Not in the registry: `rl.py` (small network, `training/train_rl.py`), `lidar_reactive.py`
(`Bug`, `Braitenberg`, and other VFH / follow-gap versions), `potential_field.py` (the registry
uses the one in `reactive.py`).

### Experts for the current datasets

All use encoders + gyro + lidar -> EKF pose, lidar -> tracker -> obstacles, a Lyapunov law and a
CBF safety filter. They differ in how they get around obstacles.

| Name | How | Decision memory |
|---|---|---|
| `lyapunov_memoryless` (A*) | grid route rebuilt every step | no |
| `lyapunov_edge` | aims just past the edge of the blocking group | no |
| `lyapunov_cbf_ekf_escape` (old, `cbf_escape.py`) | no route; side-steps when stuck | yes |

The experts are added to the registry at run time by their collection scripts. The old expert made
the `datasets_samesize` data, which is no longer in `data/`.

## How the data is generated

1. `data/worlds.py` builds a random world from `(scenario, seed)` and redraws it until it matches
   the scenario's definition. Obstacles are all one size (0.5 m boxes, 0.25 m radius cylinders).
   - Static scenarios: `sparse`, `medium`, `crowded`, `clustered`, `barrier`, `u_trap`
   - Moving: `moving_sparse`, `moving_crowded`, `moving_slow`, `moving_fast`, `crossing`,
     `head_on`, `mixed`. Movers bounce off walls, boxes and each other, and ignore the robot.
2. `data/generate.py` runs one episode at 20 Hz (60 s limit): read sensors, EKF pose, track
   obstacles from lidar, expert chooses `(v, w)`, log the step, drive.
3. An episode ends in `success` (estimated position within 0.25 m of goal), `collision` or `timeout`.
4. About 1000 episodes per dataset, seeds 0 upwards, **all kept**, failures included.

```bash
../../.venv/bin/python -m data.collect_expert         # A* expert
../../.venv/bin/python -m data.collect_expert_edge    # edge expert
../../.venv/bin/python -m data.make_split             # split.csv, 80/10/10 by scenario
```

Output: `data/datasets_lyapunov/<name>/` with `.tar`, `.manifest.csv`, `.split.csv`, `.info.json`,
for `{static,moving}_samesize_{lyapunov_memoryless,lyapunov_edge}`. Each episode is a
`.jsonl.gz` (one line per step) plus `.meta.json`.

| Per-step key | Contents |
|---|---|
| `policy_input` | goal `[distance, bearing]`, pose `[x, y, yaw]`, up to 12 obstacles `[ahead, left, v_ahead, v_left, radius]` |
| `input` | raw goal, previous action, EKF pose (`odom_pose`), lidar, IMU, encoder |
| `output` | expert `v`, `w`, `dv`, `dw` |
| `estimate` | tracked obstacles |
| `truth` | simulator state, for evaluation only |
| `transition` | progress, clearance, collision, success, done |

`data/collect.py` and `data/README.md` describe an earlier, larger collection (13 experts, most
with exact obstacle positions). The "exact positions" note in `README.md` does not apply to the
current experts.

## Training and testing

```bash
../../.venv/bin/python -m imitation.train --algo bc|gail|airl --seed 0
../../.venv/bin/python -m imitation.test     # -> imitation/results/{episodes,summary}.csv
python3 imitation/plot.py                    # curves (needs matplotlib)
```

- Observation: 79 numbers built from `policy_input` (`imitation/obs.py`). Action: `(v, w)` with
  v in [-0.3, 0.8] m/s and w in [-2, 2] rad/s, scaled to [-1, 1].
- Seeds: 0-166 dataset, 1000-89999 practice during training, 100000+ new-world test.

Results in `imitation/results/summary.csv` as of 2026-12-13, 600 new worlds, one seed each:

| Model | Success | Collision | Timeout |
|---|---|---|---|
| expert | 96.0% | 0.2% | 3.8% |
| BC | 67.5% | 31.8% | 0.7% |
| AIRL | 42.3% | 43.8% | 13.8% |
| GAIL | 28.8% | 71.2% | 0.0% |
| straight to goal, ignores obstacles | 21.5% | 78.5% | 0.0% |

## Things to get right

- `split.csv` lists successful episodes only. Failed ones stay in `manifest.csv` and the `.tar`, so
  a loader that reads every file in the tar must filter on `outcome` itself.
- `imitation/expert.py` caches its arrays in `imitation/cache/`. Delete the cache after changing
  a dataset or its split.
- Never give `truth` to a policy.
- Do not mix the two experts in one training set.
- `obstacles` has a variable length (0-12): pad and mask it.
- `odom_pose` and `goal` come from the lidar-corrected EKF, not plain odometry.
- Many worlds need no avoidance: report the straight-to-goal baseline next to any success rate.

More detail: `docs/README.md` (experts, datasets, weaknesses), `CONTROLLERS.md`.
