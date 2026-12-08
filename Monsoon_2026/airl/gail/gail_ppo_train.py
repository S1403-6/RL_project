"""
gail/gail_ppo_train.py
======================
GAIL training entry point. Uses the *same* pipeline, environment, demonstrations, BC warm start
and PPO settings as AIRL (../adversarial_trainer.py); only the discriminator differs
(discriminator.py: D(s, a), reward -log(1 - D)).

    python gail/gail_ppo_train.py --total-steps 500000

Outputs:
    gail/gail_ppo_model.zip, gail/gail_ppo_model_best.zip, gail/gail_ppo_model_discriminator*.pth
    results/gail/gail_training_metrics.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.use_method_dirs()
from adversarial_trainer import add_args, train  # noqa: E402
from discriminator import GAILDiscriminator  # noqa: E402

if __name__ == "__main__":
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    train(GAILDiscriminator, paths.GAIL_PREFIX, ap.parse_args(), paths.GAIL_METRICS)
