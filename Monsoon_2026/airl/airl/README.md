# AIRL

Adversarial Inverse Reinforcement Learning (Fu et al. 2018) on the shared PyBullet navigation
task (`../airl_env.py`).

| file | purpose |
|---|---|
| `airl_discriminator.py` | `g(s)` (state-only reward) and `h(s)` (shaping potential); `f = g(s) + γ·h(s')·(1−done) − h(s)`, discriminator logit `f − log π(a|s)` |
| `airl_ppo_train.py` | training: SB3 PPO with the PPO reward `f − log π`, DAC absorbing states, BC warm start (algorithm in `../adversarial_trainer.py`) |
| `airl_main.py` | one-episode trajectory figure → `../results/airl/airl_trajectory_<scenario>.png` |
| `simulate_airl.py` | live PyBullet simulation with different start and goal points |
| `airl_ppo_model_best.zip` | policy with the best rolling training success (used for evaluation) |
| `airl_ppo_model.zip` | final policy after 500k steps (degraded late in training; see the caveat in the root README) |
| `airl_ppo_model_discriminator(_best).pth` | the learned reward (g, h) |

Run from the repository root:

```bash
python airl/simulate_airl.py                              # watch it drive (GUI)
python airl/simulate_airl.py --start -10 -5 --goal 12 6   # your own start / goal
python airl/airl_main.py --scenario diagonal --no-gui     # trajectory figure
python airl/airl_ppo_train.py --total-steps 500000        # retrain (≈1.7 h, 2 CPU threads)
```

Results are in `../results/airl/`:
- `airl_eval.md`: per-scenario success, collisions and more;
- `airl_training_metrics.csv`;
- `reward_airl.json`;
- the trajectory figures.

On unseen episodes of the training scenario types, success is 0.72 and the collision rate 0.15.
On the held-out types, success is 0.58 and the collision rate 0.25.
