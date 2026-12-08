# AIRL evaluation

Evaluation: 30 seeded episodes per scenario (seeds 50000+), deterministic policies.

| method | scenario | success | collision | wall_hit | timeout | time_to_goal_s | spl | min_clearance |
|---|---|---|---|---|---|---|---|---|
| airl | original | 1.00 | 0.00 | 0.00 | 0.00 | 7.65 | 1.00 | 0.35 |
| airl | left_right | 0.80 | 0.07 | 0.10 | 0.03 | 8.25 | 0.92 | 0.44 |
| airl | right_left | 0.67 | 0.10 | 0.20 | 0.03 | 7.45 | 0.95 | 0.56 |
| airl | vertical | 0.70 | 0.30 | 0.00 | 0.00 | 4.20 | 0.96 | 0.30 |
| airl | diagonal | 0.77 | 0.13 | 0.10 | 0.00 | 7.81 | 0.93 | 0.55 |
| airl | random | 0.67 | 0.13 | 0.20 | 0.00 | 6.08 | 0.91 | 0.38 |
| airl | fast_obstacles | 0.63 | 0.27 | 0.10 | 0.00 | 6.41 | 0.88 | 0.29 |
| airl | crowded | 0.53 | 0.23 | 0.20 | 0.03 | 6.25 | 0.89 | 0.34 |
| airl | ALL_train | 0.72 | 0.15 | 0.12 | 0.01 | 6.82 | 0.93 | 0.45 |
| airl | ALL_held_out | 0.58 | 0.25 | 0.15 | 0.02 | 6.34 | 0.88 | 0.31 |
