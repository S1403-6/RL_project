# GAIL baseline

GAIL uses the same environment, expert data, BC warm start, PPO settings and trainer as AIRL
(`../adversarial_trainer.py`). Only the discriminator differs:

* `discriminator.py`: `GAILDiscriminator` scores the input `[s (with absorbing flag), a]` and
  gives PPO the reward `softplus(logit) = −log(1 − D)`. Absorbing states are handled the same way
  as in AIRL.
* `gail_ppo_train.py`: entry point. Writes `gail_ppo_model.zip`, `gail_ppo_model_best.zip` and
  `gail_ppo_model_discriminator(_best).pth` here, and `../results/gail/gail_training_metrics.csv`.
* `gail_env.py`: re-exports `../airl_env.py` (`GailNavEnv = AirlNavEnv`).
* `main.py`: one-episode trajectory figure → `../results/gail/gail_trajectory_<scenario>.png`.
* `simulate_gail.py`: live PyBullet simulation with different start and goal points.

Run from the repo root:

```bash
python gail/simulate_gail.py                              # watch it drive (GUI)
python gail/simulate_gail.py --start -10 -5 --goal 12 6   # your own start / goal
python gail/main.py --no-gui                              # trajectory figure
python gail/gail_ppo_train.py --total-steps 500000        # retrain (≈1.7 h)
```

Or run the whole pipeline with `run_pipeline.sh`.

Results (in `../results/gail/`; 500k steps, best checkpoint, 30 unseen episodes per scenario):

| scenarios | success | collision |
|---|---|---|
| training families | 0.63 | 0.20 |
| held-out families | 0.58 | 0.27 |

AIRL scores 0.72 / 0.15 on the training families and 0.58 / 0.25 on the held-out ones; see the
root README. GAIL's reward stays positive throughout training (mean ≈ +0.6), so it acts mostly as
a survival bonus and does little to discourage collisions.
