# Experts, datasets and their weaknesses (as of 2026-12-13)

## What each expert does

All three use: encoders + gyro + lidar -> EKF -> robot pose; lidar -> tracker -> obstacle position,
velocity, radius; Lyapunov law -> (v, w); CBF safety filter. They differ in how they get around
an obstacle.

| Name | How it gets around obstacles | Decision memory | Code |
|---|---|---|---|
| `lyapunov_memoryless` (A*) | aims along a grid-search route, rebuilt every step | no | `controllers/lyapunov_memoryless.py` |
| `lyapunov_edge` | aims just past the edge of the blocking group | no | `controllers/lyapunov_edge.py` |
| `lyapunov_cbf_ekf_escape` (old) | no route; the CBF reacts, and a side-step frees it when stuck | yes | `controllers/cbf_escape.py` |

**`lyapunov_memoryless`.** If tracked obstacles block the straight line to the goal, it finds a
short way round them with A* on a grid and steers towards a point on that route. If no command
satisfies the CBF, it takes the move that keeps the most clearance.

**`lyapunov_edge`.** No route search. If the line to the goal is blocked, it aims just past the
left or right edge of the blocking group, preferring the shorter detour and smaller turn. Same
safety filter and fallback as the A* expert.

**`lyapunov_cbf_ekf_escape` (old).** Steers straight for the goal and lets the CBF adjust the
command near obstacles. If it has moved less than 0.25 m in about 3 s, it aims at a temporary side
point for up to 4 s, alternating sides. That point is hidden state and was not recorded, so the
same input can give different actions. It made the `datasets_samesize` data, which is no longer in
`data/` and is not covered by the rest of this file.

## Datasets: `data/datasets_lyapunov/`

`{static,moving}_samesize_{lyapunov_memoryless,lyapunov_edge}`. Obstacles all one size.
167 episodes per static scenario and 143 per moving one, seeds 0 upwards, all kept: results are
never used to select episodes. Worlds come from `data/worlds.py`, which checks each against its
scenario's definition. Moving obstacles bounce off walls, boxes and each other, and ignore the robot.
`split.csv` (made afterwards by `data.make_split`) lists successful episodes only, about 80/10/10
inside each scenario. A world's part depends on its seed, so both experts put it in the same part.
Failed episodes stay in the `.tar` and `manifest.csv`. Because the test part holds only worlds the
expert solved, also evaluate on new worlds, keeping every one.
Per step: `policy_input` (what the expert decided from), raw lidar / IMU / encoder, `output` (v, w),
`estimate`, and `truth` (evaluation only).

| Set | Expert | Episodes | Success | Collisions | Timeouts | Steps |
|---|---|---|---|---|---|---|
| static | A* | 1002 | 977 | 7 | 18 | 203,152 |
| static | edge | 1002 | 969 | 2 | 31 | 200,459 |
| moving | A* | 1001 | 958 | 43 | 0 | 167,500 |
| moving | edge | 1001 | 958 | 43 | 0 | 157,143 |

## Weaknesses

- **Lyapunov alone cannot avoid obstacles.** It only drives to the goal; the aim point and the
  CBF do the avoiding, and then the Lyapunov stability guarantee no longer holds.
- **crossing** is the weakest moving scenario for both (see the manifest).
- **moving_fast** is weaker for edge than for A*.
- **clustered, crowded, u_trap** cause most static timeouts, especially for edge.
- Obstacles ignore the robot. One size only.

## Concerns for GAIL / AIRL

1. Many moving worlds (about half in the earlier worlds) can be solved by driving straight at the goal and ignoring
   obstacles. Report results separately for the worlds where that fails.
2. No decision memory, but `policy_input` contains EKF and tracker estimates, which use past
   scans. A learner fed raw sensors instead needs a short history to estimate velocity.
3. The A* expert's choices come from a route search and change more abruptly; this may be
   harder to imitate (not tested).
4. `odom_pose` is the EKF pose, corrected with lidar, and `goal` is computed from it.
5. `prev_action` is stored; behaviour cloning can learn to repeat it.
6. A policy must handle v down to -0.3 m/s (the experts reverse in about 4% of steps).
7. Do not mix the two experts in one training set.

## Testing a policy

    python -m evaluation.replay predict --set static --expert edge --policy my_model:act
    python -m evaluation.replay drive   --set moving --expert astar --policy my_model:act

`predict` gives the policy the recorded inputs. `drive` lets it control the robot in the same
worlds, so its inputs differ once it moves differently.
