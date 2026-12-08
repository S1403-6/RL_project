# GAIL evaluation

Evaluation: 30 seeded episodes per scenario (seeds 50000+), deterministic policies.

| method | scenario | success | collision | wall_hit | timeout | time_to_goal_s | spl | min_clearance |
|---|---|---|---|---|---|---|---|---|
| gail | original | 1.00 | 0.00 | 0.00 | 0.00 | 7.80 | 0.99 | 0.29 |
| gail | left_right | 0.57 | 0.13 | 0.30 | 0.00 | 8.14 | 0.91 | 0.53 |
| gail | right_left | 0.70 | 0.13 | 0.17 | 0.00 | 7.39 | 0.94 | 0.43 |
| gail | vertical | 0.60 | 0.37 | 0.03 | 0.00 | 4.41 | 0.94 | 0.23 |
| gail | diagonal | 0.63 | 0.13 | 0.23 | 0.00 | 7.96 | 0.92 | 0.40 |
| gail | random | 0.67 | 0.23 | 0.10 | 0.00 | 5.43 | 0.95 | 0.37 |
| gail | fast_obstacles | 0.60 | 0.30 | 0.10 | 0.00 | 5.24 | 0.95 | 0.27 |
| gail | crowded | 0.57 | 0.23 | 0.20 | 0.00 | 6.00 | 0.92 | 0.34 |
| gail | ALL_train | 0.63 | 0.20 | 0.17 | 0.00 | 6.66 | 0.93 | 0.39 |
| gail | ALL_held_out | 0.58 | 0.27 | 0.15 | 0.00 | 5.61 | 0.93 | 0.31 |
