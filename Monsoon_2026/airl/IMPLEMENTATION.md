# AIRL and GAIL: what is implemented, how it works, and why AIRL ended up better

This document explains the implementation behind the AIRL-vs-GAIL comparison. For results and run
commands see [README.md](README.md). Code: [airl/](airl/), [gail/](gail/), shared trainer
[adversarial_trainer.py](adversarial_trainer.py).

---

## 1. Task and pipeline

| piece | what it is | file |
|---|---|---|
| Environment | PyBullet 32 × 16 m arena, differential-drive robot, 15 moving obstacles, 20 Hz, 400-step limit. The robot sees only an onboard camera, turned into a **32-D feature vector** by a CNN. Action = 2-D (linear, angular velocity) in [−1, 1]. | [airl_env.py](airl_env.py), [feature_extractor.py](feature_extractor.py), [obstacle_manager.py](obstacle_manager.py) |
| Expert | Privileged Lyapunov controller plus a predictive safety filter (~95 % success). It sees the true state, which the learner does not. | [expert_controller.py](expert_controller.py) |
| Demonstrations | Expert rollouts with DART-style noise injected into the executed action but clean expert labels stored. | [collect_dataset.py](collect_dataset.py) → `demo_dataset.npz` |
| BC warm start | MSE regression of the expert action from the 32-D features. | [bc/train_imitation.py](bc/train_imitation.py) |
| Adversarial training | SB3 PPO (generator) plus a discriminator. **The environment reward is never used for learning**, only logged. | [adversarial_trainer.py](adversarial_trainer.py) |
| AIRL / GAIL | Only the discriminator class and the reward formula differ. | [airl/airl_discriminator.py](airl/airl_discriminator.py), [gail/discriminator.py](gail/discriminator.py) |
| Evaluation | 30 seeded unseen episodes per scenario, deterministic policy; train families plus held-out `fast_obstacles` and `crowded`. | [evaluate.py](evaluate.py), [reward_analysis.py](reward_analysis.py) |

Both methods share the same environment, data, BC warm start, PPO hyper-parameters, trainer and
seeds, so differences come from the discriminator and reward alone.

---

## 2. Notation

* `s` = normalised 32-D observation, `a` = action, `s'` = next observation, `γ = 0.99`
* `π(a|s)` = current PPO policy (diagonal Gaussian), `D(·)` = discriminator, σ = sigmoid
* expert data `𝒟_E`, recent policy data `𝒟_π` (replay of the last 16 384 transitions)
* `s_a` = the **absorbing state** (see §5)

---

## 3. GAIL (Ho & Ermon 2016)

**Discriminator.** One MLP (33 + 2 → 256 → 256 → 1) on the state (with absorbing flag) and action:

```
logit(s, a) = D_ψ(s, a),      D = σ(logit)
```

**Loss** (expert label 1, policy label 0):

```
L_D = −E_{𝒟_E}[log D(s,a)] − E_{𝒟_π}[log(1 − D(s,a))] + λ_GP · GP
```

**PPO reward:**

```
r_GAIL(s, a) = −log(1 − D(s, a)) = softplus(logit)
```

**Working.** `D` learns to tell expert from policy pairs. PPO is paid for looking expert-like.
Because `−log(1 − D) ≥ 0`, the reward is **always positive**: the agent earns reward for every
step it stays alive, whether or not its action is good. In practice GAIL's reward is a survival
bonus plus a weak "expert-likeness" term. Mean GAIL reward stayed around +0.6 for the whole run.

---

## 4. AIRL (Fu, Luo & Levine 2018)

**Discriminator.** Two MLPs, each (32 + 1 → 256 → 256 → 1):

```
g(s)  : state-only reward       h(s) : shaping potential
f(s, a, s') = g(s) + γ · h(s') − h(s)
```

**The AIRL discriminator is a function of `f` and the policy's own log-probability:**

```
D(s, a, s') = exp(f) / ( exp(f) + π(a|s) )
logit       = log D − log(1 − D) = f(s, a, s') − log π(a|s)
```

**Loss** is the same BCE as GAIL, with this logit.

**PPO reward** (the real AIRL reward, not just `f`):

```
r_AIRL(s, a, s') = log D − log(1 − D) = f(s, a, s') − log π(a|s)
```

**Working.**

* At the optimum, `f` recovers the expert's advantage function. The potential `h` absorbs the
  reward-shaping term `γh(s') − h(s)`, leaving `g(s)` as a reward that depends only on the state.
  This is what makes the reward "disentangled" and transferable.
* `− log π(a|s)` is a per-step **entropy bonus**, so the PPO objective is maximum-entropy RL on
  reward `f`. It also makes the discriminator compare expert and policy *under the policy's own
  density*, which is a sharper signal than GAIL's `D(s,a)`.
* `f` can be negative. Poor actions and states that precede collisions get a negative reward, so
  AIRL gives a real penalty for bad behaviour and not just a smaller bonus.

---

## 5. Shared machinery (identical for both methods)

All of it lives in [adversarial_trainer.py](adversarial_trainer.py). Per PPO rollout, a callback
runs **before** PPO's update:

1. **Store transitions** `(s, raw action, s', terminal)` in the policy replay.
2. **Train the discriminator** for 10 minibatches of 256: BCE (expert = 1, policy = 0), gradient
   penalty, Adam (lr 3e-4, β₁ = 0.5).
3. **Relabel rewards.** Replace the rollout-buffer rewards with the discriminator reward, divide
   by a running std, recompute GAE returns and advantages.
4. **Critic warm-up.** For the first 10 rollouts only the critic trains, with the actor frozen.

**Gradient penalty.** Interpolate expert and policy samples `x̂ = εx_E + (1−ε)x_π` and penalise
`(‖∇ score(x̂)‖ − 1)²` with weight 10. The score is `logit` for GAIL and `f` for AIRL. This keeps the
discriminator smooth so the reward does not collapse.

**Absorbing states (DAC, Kostrikov et al. 2019).** Without them, any reward that is always positive
(GAIL) teaches the agent to avoid ending the episode, and any reward that is mostly negative teaches
it to end early. Our fix:

* Every terminal transition (goal, collision, wall) goes to a special state `s_a = [0,…,0, 1]`,
  signalled by a 33rd input.
* One self-loop `s_a → s_a` is added to expert and policy data for each terminal transition.
* AIRL sets `h(s_a) = 0`, so a terminal step has `f = g(s) − h(s) + 0`; the self-loop has logit `g(s_a)`
  with `log π := 0`.
* The learned value of staying in `s_a` forever is added to the terminal step:
  `r_terminal += γ · r_abs / (1 − γ)`, where `r_abs = g(s_a)` for AIRL and
  `softplus(D(s_a, 0))` for GAIL. No hand-made goal bonus is needed.
* Time-limit truncations are **not** terminal: they bootstrap with `γ · V(s')`.

**Other stabilisers.** BC-initialised policy, `log_std` initialised to −1.6, `target_kl = 0.02`, lr
1e-4, 16 384-transition replay for the discriminator, best-checkpoint saving by rolling-100 training
success.

---

## 6. What made AIRL better than GAIL

Results (500k steps, best checkpoint, 30 unseen episodes per scenario):

| | train: success / collision | held-out: success / collision |
|---|---|---|
| AIRL | **0.72 / 0.15** | 0.58 / 0.25 |
| GAIL | 0.63 / 0.20 | 0.58 / 0.27 |
| BC | 0.61 / 0.29 | 0.45 / 0.48 |
| Expert | 0.93 / 0.06 | 0.85 / 0.10 |

Reward quality (AUC of the learned reward ranking expert above worse behaviour, in
[results/comparison/reward_comparison.md](results/comparison/reward_comparison.md)): AIRL `f` scores
0.80 against random actions and GAIL 0.54; AIRL's reward drops by −0.72 std just before collisions
and GAIL's by −0.24.

### Changes that gave AIRL its advantage

| # | change | why it helps |
|---|---|---|
| 1 | **Reward = `f − log π`, the real AIRL reward**, not only `f`. | Adds the entropy bonus and matches the discriminator's logit, so the policy optimises exactly what the discriminator scores. |
| 2 | **`log π` computed on the raw, unclipped sampled action.** | The environment clips actions to [−1, 1]; evaluating `log π` on the clipped action gives a wrong density and a biased discriminator. Using the stored raw action makes the ratio `f` vs `π` exact. |
| 3 | **Disentangled `g(s)` + `h(s)`.** | The reward depends only on the state, so it is not tied to the policy's actions. The shaping term `h` takes up the dynamics-dependent part. |
| 4 | **DAC absorbing states with `h(s_a) = 0` and a learned `r_abs`.** | Removes survival and termination bias. This matters most for AIRL, whose `f` is signed, so without it the agent could learn to crash (negative rewards) to end episodes early, or hover forever. |
| 5 | **Rewards relabelled in the PPO buffer, then GAE recomputed.** | PPO learns from the current discriminator rather than a stale one. |
| 6 | **Time-limit truncation bootstrapped with `γV(s')`** rather than treated as terminal. | Stops the critic from learning that the 400th step is "bad". |
| 7 | **Gradient penalty on `f`.** | Keeps `f` smooth and bounded, which keeps the reward scale from exploding. |
| 8 | **Critic warm-up, BC warm start, `log_std` init −1.6, `target_kl 0.02`.** | Stops a random critic from destroying the BC-initialised policy at the start. |
| 9 | **Best-checkpoint selection.** | AIRL peaked around 300k steps (rolling success ≈ 0.79) and drifted down later. |

### v2: fixing AIRL's late-training collapse

**Diagnosis (v1 training logs).** AIRL's policy std rose steadily, 0.20 → 0.27 → 0.34 → 0.39 over
500k steps, and rolling success fell from 0.76 to 0.29 as it rose. GAIL's std fell slightly
(0.20 → 0.17) and GAIL did not collapse.

**Why this happens in AIRL specifically.** The reward is `f(s, a, s') − log π(a|s)`, and `f` is
state-only: `g(s) + γh(s') − h(s)`. The action affects `f` only through `s'`, one 50 ms step later,
which is a tiny effect. So the only strongly action-dependent term is `−log π`, the entropy bonus.
It pays more for every increase in std, and nothing in the reward pushes back until the extra noise
causes crashes. That is too late for the discriminator to correct. GAIL has no `−log π` term, so
this pressure doesn't exist there.

**Changes in v2** (in [adversarial_trainer.py](adversarial_trainer.py), applied to **both** methods so
the comparison stays fair):

| change | default | effect |
|---|---|---|
| Bound the policy std to `[0.05, 0.25]` | `--max-std 0.25` | The true AIRL reward `f − log π` is kept unchanged, but the entropy bonus can no longer inflate the std without limit. GAIL's std (0.17 to 0.20) is inside the bound, so this hardly affects it. |
| Decay the policy and discriminator learning rates linearly to 10 % | `--lr-floor 0.1` | The policy and reward settle at the end of training instead of drifting. |
| Pick the best checkpoint with a deterministic validation run | `--val-every 15 --val-episodes 15` | v1 picked the checkpoint by *stochastic* training success, which is not how evaluation runs. v2 runs 15 deterministic episodes on seeds 70000+, which are disjoint from evaluation (50000+) and reward analysis (90000+). |

The v1 models and results are kept in `archive/v1/`. Set `--max-std 0 --no-lr-decay --val-every 0`
to reproduce v1 behaviour.

### Be careful about what these results prove

* Items 4 to 9 are **shared by GAIL too**. They make both methods work, and they are not what separates
  them. What is AIRL-specific is items 1 to 3 (the `f − log π` reward and the `g`/`h` structure) and
  how it interacts with absorbing states (item 4).
* **No per-item ablation was run.** The table above says why each change should help in theory. It
  does not measure how much each one contributed.
* The AIRL lead is **modest**: +9 points success on the training scenarios, **no difference** on the
  held-out scenarios, with 30 episodes per scenario (one seed of training). With this sample size,
  differences of a few points are within noise. The stronger evidence is the reward-quality analysis.
* AIRL is **less stable late in training**: success fell from ≈ 0.79 to ≈ 0.3 by 500k steps. The
  numbers above use the best checkpoint, chosen on rolling *training* success, not on the evaluation
  episodes.
* Both methods remain far below the expert (0.93 success).

---

## 7. Why BC is not the best

BC trains only on states the expert visited. When it drives, small errors move it into states the expert
never saw (close to a moving obstacle, off the usual path) and it has no examples of how to recover, so
errors compound (covariate shift; Ross & Bagnell). AIRL and GAIL start from BC but interact with the
environment, so they learn to steer back to expert-like states. The gap is largest on the held-out
scenarios, where BC collides 48 % of the time and AIRL 25 %.

---

## 8. File map

```
adversarial_trainer.py        shared PPO + discriminator loop (§5)
airl/airl_discriminator.py    g, h, f, logit f − log π, reward (§4)
airl/airl_ppo_train.py        entry point, plugs AIRLDiscriminator into train()
gail/discriminator.py         D(s,a), reward softplus(logit) (§3)
gail/gail_ppo_train.py        entry point, plugs GAILDiscriminator into train()
bc/train_imitation.py         behavioural-cloning warm start
evaluate.py, reward_analysis.py, plots.py    comparison, reward quality, training curves
results/{airl,gail,bc,comparison}/           all outputs
```

Reproduce (laptop-friendly settings are in the [README](README.md)):

```bash
python bc/train_imitation.py && python airl/airl_ppo_train.py && python gail/gail_ppo_train.py
python evaluate.py --episodes 30 && python reward_analysis.py && python plots.py
```
