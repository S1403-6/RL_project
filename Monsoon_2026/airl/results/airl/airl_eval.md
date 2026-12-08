# AIRL evaluation

Evaluation: 30 seeded episodes per scenario (seeds 50000+), deterministic policies.

| method | scenario | success | collision | wall_hit | timeout | time_to_goal_s | spl | min_clearance |
|---|---|---|---|---|---|---|---|---|
| airl | original | 1.00 | 0.00 | 0.00 | 0.00 | 8.20 | 0.95 | 0.28 |
| airl | left_right | 0.70 | 0.07 | 0.20 | 0.03 | 8.46 | 0.87 | 0.51 |
| airl | right_left | 0.60 | 0.03 | 0.37 | 0.00 | 8.38 | 0.88 | 0.52 |
| airl | vertical | 0.77 | 0.23 | 0.00 | 0.00 | 3.83 | 0.94 | 0.38 |
| airl | diagonal | 0.80 | 0.07 | 0.13 | 0.00 | 8.97 | 0.84 | 0.52 |
| airl | random | 0.77 | 0.07 | 0.17 | 0.00 | 5.27 | 0.95 | 0.53 |
| airl | fast_obstacles | 0.70 | 0.20 | 0.10 | 0.00 | 5.27 | 0.92 | 0.38 |
| airl | crowded | 0.67 | 0.20 | 0.13 | 0.00 | 5.72 | 0.91 | 0.40 |
| airl | ALL_train | 0.73 | 0.09 | 0.17 | 0.01 | 6.91 | 0.90 | 0.49 |
| airl | ALL_held_out | 0.68 | 0.20 | 0.12 | 0.00 | 5.49 | 0.92 | 0.39 |
