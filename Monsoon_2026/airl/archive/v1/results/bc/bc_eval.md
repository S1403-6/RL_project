# BC evaluation

Evaluation: 30 seeded episodes per scenario (seeds 50000+), deterministic policies.

| method | scenario | success | collision | wall_hit | timeout | time_to_goal_s | spl | min_clearance |
|---|---|---|---|---|---|---|---|---|
| bc | original | 1.00 | 0.00 | 0.00 | 0.00 | 7.65 | 0.99 | 0.29 |
| bc | left_right | 0.53 | 0.33 | 0.13 | 0.00 | 7.32 | 0.94 | 0.27 |
| bc | right_left | 0.53 | 0.27 | 0.20 | 0.00 | 7.59 | 0.92 | 0.28 |
| bc | vertical | 0.70 | 0.17 | 0.13 | 0.00 | 4.32 | 0.94 | 0.31 |
| bc | diagonal | 0.63 | 0.30 | 0.07 | 0.00 | 7.54 | 0.94 | 0.33 |
| bc | random | 0.63 | 0.37 | 0.00 | 0.00 | 5.73 | 0.95 | 0.28 |
| bc | fast_obstacles | 0.47 | 0.50 | 0.03 | 0.00 | 4.71 | 0.96 | 0.24 |
| bc | crowded | 0.43 | 0.47 | 0.07 | 0.03 | 5.43 | 0.96 | 0.24 |
| bc | ALL_train | 0.61 | 0.29 | 0.11 | 0.00 | 6.39 | 0.94 | 0.30 |
| bc | ALL_held_out | 0.45 | 0.48 | 0.05 | 0.02 | 5.05 | 0.96 | 0.24 |
