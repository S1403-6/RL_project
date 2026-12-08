"""
airl/airl_ppo_train.py
======================
AIRL training entry point (SB3 PPO generator + AIRL discriminator, DAC absorbing states).

    python airl/airl_ppo_train.py --total-steps 500000

Needs demo_dataset.npz / obs_stats.npz (collect_dataset.py) and bc/bc_policy.zip (bc/train_imitation.py).
Outputs:
    airl/airl_ppo_model.zip                    final PPO policy
    airl/airl_ppo_model_best.zip               policy with the best rolling training success
    airl/airl_ppo_model_discriminator*.pth     discriminator (g, h) weights
    results/airl/airl_training_metrics.csv     per-iteration training log
See ../adversarial_trainer.py for the algorithm and airl_discriminator.py for the AIRL formulas.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.use_method_dirs()
from adversarial_trainer import add_args, train  # noqa: E402
from airl_discriminator import AIRLDiscriminator  # noqa: E402

if __name__ == "__main__":
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    train(AIRLDiscriminator, paths.AIRL_PREFIX, ap.parse_args(), paths.AIRL_METRICS)
