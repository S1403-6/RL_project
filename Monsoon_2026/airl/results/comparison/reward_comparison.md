Learned-reward diagnostics (15 episodes per source). AUC > 0.5 = expert ranked higher; positive Spearman = reward rises with clearance / goal progress; negative z = reward drops in the 5 steps before a collision.

| learned reward | auc_expert_vs_expert_noisy | auc_expert_vs_expert_bad | auc_expert_vs_random | auc_expert_vs_policy | spearman_vs_clearance | spearman_vs_goal_progress | z_reward_before_collision |
|---|---|---|---|---|---|---|---|
| AIRL f(s,a,s') | +0.524 | +0.573 | +0.785 | +0.597 | -0.049 | +0.349 | -1.863 |
| AIRL g(s) | +0.525 | +0.574 | +0.787 | +0.598 | -0.052 | +0.343 | -1.724 |
| GAIL -log(1-D) | +0.509 | +0.512 | +0.636 | +0.643 | +0.051 | +0.151 | -1.167 |
