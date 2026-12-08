# EXPERT evaluation

Evaluation: 30 seeded episodes per scenario (seeds 50000+), deterministic policies.

| method | scenario | success | collision | wall_hit | timeout | time_to_goal_s | spl | min_clearance |
|---|---|---|---|---|---|---|---|---|
| expert | original | 1.00 | 0.00 | 0.00 | 0.00 | 7.60 | 0.97 | 0.54 |
| expert | left_right | 0.90 | 0.07 | 0.00 | 0.03 | 7.40 | 0.95 | 0.55 |
| expert | vertical | 0.97 | 0.03 | 0.00 | 0.00 | 4.87 | 0.91 | 0.46 |
| expert | right_left | 0.97 | 0.03 | 0.00 | 0.00 | 7.90 | 0.94 | 0.55 |
| expert | random | 0.90 | 0.07 | 0.00 | 0.03 | 5.84 | 0.93 | 0.50 |
| expert | diagonal | 0.90 | 0.10 | 0.00 | 0.00 | 7.80 | 0.94 | 0.57 |
| expert | crowded | 0.80 | 0.20 | 0.00 | 0.00 | 7.09 | 0.88 | 0.40 |
| expert | fast_obstacles | 0.90 | 0.00 | 0.00 | 0.10 | 7.17 | 0.83 | 0.46 |
| expert | ALL_train | 0.93 | 0.06 | 0.00 | 0.01 | 6.75 | 0.94 | 0.53 |
| expert | ALL_held_out | 0.85 | 0.10 | 0.00 | 0.05 | 7.13 | 0.85 | 0.43 |
