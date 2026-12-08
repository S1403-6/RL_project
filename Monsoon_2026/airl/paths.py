"""
paths.py
========
Single place that defines where everything lives.

    <root>/            shared code: environment, expert, dataset, trainer, evaluation
    <root>/airl/       AIRL code + trained AIRL models
    <root>/gail/       GAIL code + trained GAIL models
    <root>/bc/         behavioural-cloning code + trained BC model
    <root>/results/    all outputs: results/airl, results/gail, results/bc, results/comparison

Scripts inside airl/, gail/ and bc/ add <root> to sys.path and then `import paths`;
`paths.use_method_dirs()` makes the per-method modules (airl_discriminator, discriminator, ...)
importable from anywhere.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
AIRL_DIR = os.path.join(ROOT, "airl")
GAIL_DIR = os.path.join(ROOT, "gail")
BC_DIR = os.path.join(ROOT, "bc")

RESULTS = os.path.join(ROOT, "results")
RESULTS_AIRL = os.path.join(RESULTS, "airl")
RESULTS_GAIL = os.path.join(RESULTS, "gail")
RESULTS_BC = os.path.join(RESULTS, "bc")
RESULTS_COMPARISON = os.path.join(RESULTS, "comparison")
RESULT_DIRS = {"airl": RESULTS_AIRL, "gail": RESULTS_GAIL, "bc": RESULTS_BC, "expert": RESULTS_COMPARISON}

# shared data
DEMO_PATH = os.path.join(ROOT, "demo_dataset.npz")
OBS_STATS_PATH = os.path.join(ROOT, "obs_stats.npz")

# models (stay next to the code of their method)
BC_PATH = os.path.join(BC_DIR, "bc_policy.zip")
AIRL_PREFIX = os.path.join(AIRL_DIR, "airl_ppo_model")      # + .zip / _best.zip / _discriminator(_best).pth
GAIL_PREFIX = os.path.join(GAIL_DIR, "gail_ppo_model")
BEST_MODELS = {"bc": BC_PATH, "gail": GAIL_PREFIX + "_best.zip", "airl": AIRL_PREFIX + "_best.zip"}

# training logs (go to results/)
AIRL_METRICS = os.path.join(RESULTS_AIRL, "airl_training_metrics.csv")
GAIL_METRICS = os.path.join(RESULTS_GAIL, "gail_training_metrics.csv")
BC_METRICS = os.path.join(RESULTS_BC, "bc_training_metrics.csv")


def use_method_dirs():
    for d in (AIRL_DIR, GAIL_DIR, BC_DIR):
        if d not in sys.path:
            sys.path.append(d)


def ensure_result_dirs():
    for d in (RESULTS_AIRL, RESULTS_GAIL, RESULTS_BC, RESULTS_COMPARISON):
        os.makedirs(d, exist_ok=True)
