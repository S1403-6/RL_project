# GAIL evaluation

Evaluation: 30 seeded episodes per scenario (seeds 50000+), deterministic policies.

| method | scenario | success | collision | wall_hit | timeout | time_to_goal_s | spl | min_clearance |
|---|---|---|---|---|---|---|---|---|
| gail | original | 0.00 | 1.00 | 0.00 | 0.00 | nan | nan | -0.01 |
| gail | left_right | 0.40 | 0.50 | 0.10 | 0.00 | 6.55 | 0.97 | 0.30 |
| gail | right_left | 0.40 | 0.47 | 0.13 | 0.00 | 6.88 | 0.97 | 0.28 |
| gail | vertical | 0.53 | 0.47 | 0.00 | 0.00 | 3.63 | 0.99 | 0.22 |
| gail | diagonal | 0.37 | 0.53 | 0.10 | 0.00 | 6.67 | 0.96 | 0.21 |
| gail | random | 0.50 | 0.50 | 0.00 | 0.00 | 5.64 | 0.95 | 0.19 |
| gail | fast_obstacles | 0.50 | 0.50 | 0.00 | 0.00 | 4.64 | 0.97 | 0.18 |
| gail | crowded | 0.47 | 0.47 | 0.07 | 0.00 | 4.93 | 0.97 | 0.20 |
| gail | ALL_train | 0.44 | 0.49 | 0.07 | 0.00 | 5.71 | 0.97 | 0.24 |
| gail | ALL_held_out | 0.48 | 0.48 | 0.03 | 0.00 | 4.78 | 0.97 | 0.19 |
