# Controllers

The main registry in `controllers/__init__.py` has 16 controllers plus 2 human drivers.

## Goal only, no obstacle avoidance

| Name | What it is |
|---|---|
| `do_nothing` | does nothing (baseline) |
| `go_to_goal` | simple goal reaching |
| `lyapunov` | Lyapunov goal-reaching law |

## Reactive and filter-based

| Name | What it is |
|---|---|
| `potential_field` | attraction to the goal, repulsion from obstacles |
| `vfh` | vector field histogram (lidar only) |
| `follow_gap` | follow the gap (lidar only) |
| `cbf` | CBF safety filter on a Lyapunov controller |
| `dwa` | dynamic window approach |

## Velocity obstacles

| Name | What it is |
|---|---|
| `vo`, `rvo`, `hrvo` | velocity obstacle variants |
| `orca` | ORCA |

## Predictive

| Name | What it is |
|---|---|
| `mpc` | linear MPC |
| `sfc_mpc` | safe-corridor MPC |
| `nmpc` | nonlinear MPC |
| `mppi` | sampling-based MPC |

## Human

| Name | What it is |
|---|---|
| `human_keyboard` | a person drives with the keyboard |
| `human_waypoints` | a person picks waypoints |

## Not in the main registry

| Name or file | Notes |
|---|---|
| `lyapunov_memoryless`, `lyapunov_edge` | the current experts, added by their collection scripts |
| `lyapunov_cbf_ekf_escape` (`cbf_escape.py`) | the old expert, added by its collection script |
| `rl.py` | small neural-network policy, trained with `training.train_rl` |
| `lidar_reactive.py` | has `Bug` and `Braitenberg`, plus its own versions of VFH and follow-the-gap |
| `potential_field.py` | a second potential field; the registry uses the one in `reactive.py` |
