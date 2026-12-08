# Behavioural cloning (BC)

Supervised regression of the expert's actions from the 32-D camera features. It is the baseline,
and the warm start of the PPO policy for both AIRL and GAIL.

| file | purpose |
|---|---|
| `train_imitation.py` | fits the actor (mean network) of the SB3 PPO policy with MSE on the normalized expert actions; validation uses held-out episodes → `bc_policy.zip`, `../results/bc/bc_training_metrics.csv` |
| `bc_main.py` | one-episode trajectory figure → `../results/bc/bc_trajectory_<scenario>.png` |
| `simulate_bc.py` | live PyBullet simulation with different start and goal points |
| `bc_policy.zip` | trained BC policy (best validation MSE 0.098) |

Run from the repository root:

```bash
python bc/simulate_bc.py --scenarios random crowded --episodes 2
python bc/train_imitation.py --epochs 60      # retrain (a few minutes); also writes the loss log
```

Results are in `../results/bc/`. On unseen episodes of the training scenario types, success is
0.61 and the collision rate 0.29. On the held-out types, success is 0.45 and the collision rate
0.48. BC is worse than AIRL and GAIL because of compounding errors (covariate shift): it never
learns how to recover from states the expert did not visit.
