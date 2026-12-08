# AIRL vs GAIL — camera-based robot navigation in PyBullet

A differential-drive robot must reach a goal through a 32 × 16 m PyBullet arena with 15 moving
obstacles. It sees the world only through a simulated onboard camera: `CNNFeatureExtractor` turns
each frame into a 32-D feature vector. A privileged Lyapunov expert provides demonstrations, and
two adversarial imitation methods learn from them using **the same code, data, warm start and
hyperparameters**. Only the discriminator and the reward differ:

| | discriminator logit | PPO reward |
|---|---|---|
| **AIRL** (`airl/`) | `f(s,a,s') − log π(a|s)`, with `f = g(s) + γ·h(s') − h(s)` | `f − log π` (the real AIRL reward) |
| **GAIL** (`gail/`) | `D(s, a)` | `−log(1 − D) = softplus(logit)` |

## Results (500k environment steps each, 30 seeded unseen episodes per scenario)

| method | train scenarios: success ↑ | train: collision ↓ | held-out: success ↑ | held-out: collision ↓ | original episode |
|---|---|---|---|---|---|
| **AIRL** | **0.72** | **0.15** | 0.58 | **0.25** | 1.00 |
| GAIL | 0.63 | 0.20 | 0.58 | 0.27 | 1.00 |
| BC (warm start) | 0.61 | 0.29 | 0.45 | 0.48 | 1.00 |
| Expert (privileged) | 0.93 | 0.06 | 0.85 | 0.10 | 1.00 |

* "Train scenarios" means the five training families (left_right, right_left, vertical, diagonal,
  random), evaluated on **new** seeds, so every start, goal and layout is unseen.
* "Held-out" means families never seen in training: `fast_obstacles` (2× obstacle speed) and
  `crowded` (about 20 obstacles).
* AIRL leads GAIL on 4 of the 5 training families. The full per-scenario table is in
  [results/comparison/eval_table.md](results/comparison/eval_table.md) and the plot in
  [results/comparison/eval_comparison.png](results/comparison/eval_comparison.png).

**Learned reward quality** ([results/comparison/reward_comparison.md](results/comparison/reward_comparison.md)). AIRL's
reward ranks expert behaviour above worse behaviour; GAIL's barely does:

| reward | AUC expert vs noisy | AUC expert vs bad | AUC expert vs random | drop before collision (z) |
|---|---|---|---|---|
| AIRL `f` | 0.55 | 0.66 | 0.80 | −0.72 |
| GAIL `softplus` | 0.48 | 0.42 | 0.54 | −0.24 |

GAIL's reward is always positive, so in practice it is a survival bonus. AIRL's reward goes
negative for poor actions and drops sharply just before collisions.

**Caveat.** AIRL training is less stable late in the run: rolling success peaked at 0.79 around
300k steps, then fell to about 0.3 at the end
([results/comparison/training_curves.png](results/comparison/training_curves.png)). The evaluation therefore uses the
best checkpoint by rolling training success (`*_best.zip`) for both methods.

## Folder layout

```
airl/                       ← repository root: shared code + data
├── airl_env.py             PyBullet env shared by all methods (arena, robot, 15 dynamic obstacles,
│                           camera → 32-D CNN features, scenario families, 400-step limit, 20 Hz)
├── obstacle_manager.py     obstacle motion behaviours (seeded)
├── feature_extractor.py    CNNFeatureExtractor (camera image → 32-D features)
├── expert_controller.py    Lyapunov expert + predictive safety filter (≈95 % success)
├── collect_dataset.py      expert demos (DART-style noise, clean labels) → demo_dataset.npz, obs_stats.npz
├── adversarial_trainer.py  shared AIRL/GAIL trainer: SB3 PPO + reward-relabelling callback
├── evaluate.py             seeded comparison of AIRL / GAIL / BC / expert on all scenarios
├── reward_analysis.py      is the learned reward meaningful? (AIRL vs GAIL)
├── plots.py                training curves
├── rollout_plot.py         one-episode trajectory figure (used by */…_main.py)
├── simulate.py             live PyBullet simulation (used by */simulate_*.py)
├── paths.py                where every file lives
├── run_pipeline.sh         runs every stage in order
│
├── airl/                   AIRL: airl_discriminator.py, airl_ppo_train.py, airl_main.py,
│                           simulate_airl.py, airl_ppo_model(_best).zip, discriminator .pth
├── gail/                   GAIL: discriminator.py, gail_ppo_train.py, main.py, simulate_gail.py,
│                           gail_env.py, gail_ppo_model(_best).zip, discriminator .pth
├── bc/                     BC:   train_imitation.py, bc_main.py, simulate_bc.py, bc_policy.zip
│
└── results/
    ├── airl/               airl_eval.md, airl_training_metrics.csv, reward_airl.json, airl_trajectory_original.png
    ├── gail/               gail_eval.md, gail_training_metrics.csv, reward_gail.json, gail_trajectory_original.png
    ├── bc/                 bc_eval.md, bc_trajectory_original.png (bc_training_metrics.csv on retraining)
    └── comparison/         eval_table.md, eval_comparison.png, eval.json, expert_eval.md,
                            reward_comparison.md, training_curves.png
```

## Running

Activate the environment first: `source ../gail_env/bin/activate`. Run everything from this folder.

| what | command |
|---|---|
| watch AIRL drive (live PyBullet, different start/goal points) | `python airl/simulate_airl.py` |
| same for GAIL / BC | `python gail/simulate_gail.py` · `python bc/simulate_bc.py` |
| your own start and goal | `python airl/simulate_airl.py --start -10 -5 --goal 12 6` |
| more episodes / other scenarios | `python airl/simulate_airl.py --scenarios random diagonal --episodes 3` |
| trajectory figure → results/<method>/ | `python airl/airl_main.py --scenario random --no-gui` (also `gail/main.py`, `bc/bc_main.py`) |
| retrain one method | `python bc/train_imitation.py` · `python airl/airl_ppo_train.py` · `python gail/gail_ppo_train.py` |
| re-evaluate | `python evaluate.py --episodes 30` (rebuild tables only: `--tables-only`) |

The full pipeline is laptop-friendly (2 CPUs, 1.5 GB RAM, lowest priority), and stages whose
output already exists are skipped:

```bash
systemd-run --user --unit=airl-pipeline --collect -p MemoryMax=1500M -p MemorySwapMax=0 \
    -p CPUQuota=200% -p Nice=19 -p WorkingDirectory=$PWD bash run_pipeline.sh
tail -f logs/pipeline.log          # progress
systemctl --user stop airl-pipeline  # stop
```

The pipeline takes about 5 hours: AIRL ≈ 1.7 h, GAIL ≈ 1.7 h, evaluation ≈ 25 min.

## Why BC is worse even though it is "just supervised learning"

BC only sees states the expert visited. When it drives itself, small errors take it into states
the expert never saw, such as close to a moving obstacle. There it has no example of how to
recover, so errors compound (covariate shift). AIRL and GAIL start from BC, but they interact
with the environment and learn to steer back towards expert-like states. The gap is clearest on
the held-out scenarios: BC collides in 48 % of episodes, AIRL in 25 %.

## Key implementation details

* **AIRL discriminator.** The state-only reward `g(s)` and shaping potential `h(s)` give
  `f = g(s) + γ·h(s')·(1 − done) − h(s)`. The logit is `f − log π(a|s)`, where `log π` is
  computed on the **raw, unclipped** action that PPO sampled.
* **PPO gets the real AIRL reward.** `f − log π` replaces the rollout-buffer rewards in
  `_on_rollout_end`, then returns and GAE are recomputed. Rewards are scaled by a running std.
* **Survival bias.** Instead of a goal bonus, DAC absorbing states (Kostrikov et al. 2019) are
  used: the input gains an absorbing flag, `h(absorbing) = 0`, absorbing self-loops are added to
  both expert and policy data, and terminal transitions receive `γ·r_abs / (1 − γ)`. Time-limit
  truncations are bootstrapped with `γ·V(s')`.
* **Stabilisers (shared by both methods).** BC warm start, critic warm-up (actor frozen for the
  first 10 rollouts), gradient penalty 10, a 16k-transition policy replay for the discriminator,
  observation-noise augmentation, `target_kl` 0.02, initial `log_std` −1.6.
