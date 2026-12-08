Learned-reward diagnostics (15 episodes per source). AUC > 0.5 = expert ranked higher; positive Spearman = reward rises with clearance / goal progress; negative z = reward drops in the 5 steps before a collision.

| learned reward | auc_expert_vs_expert_noisy | auc_expert_vs_expert_bad | auc_expert_vs_random | auc_expert_vs_policy | spearman_vs_clearance | spearman_vs_goal_progress | z_reward_before_collision |
|---|---|---|---|---|---|---|---|
| AIRL f(s,a,s') | +0.552 | +0.664 | +0.801 | +0.659 | -0.053 | +0.283 | -0.722 |
| AIRL g(s) | +0.550 | +0.656 | +0.796 | +0.658 | -0.052 | +0.268 | -0.630 |
| GAIL -log(1-D) | +0.475 | +0.420 | +0.537 | +0.620 | -0.135 | -0.010 | -0.242 |
