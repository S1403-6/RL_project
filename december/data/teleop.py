"""Drive the robot yourself and record the episode in the same format as the controllers.

    python -m data.teleop --mode keyboard  --scenario crowded        --seed 0
    python -m data.teleop --mode waypoints --scenario moving_crowded --seed 0 --varied

Opens the PyBullet window (click it first so it gets the keys). The episode ends on
success, collision or the time limit, and is always kept. Files go to
data/human_datasets/all/human_<mode>/<scenario>_<seed>.jsonl.gz (+ .meta.json); the same
(scenario, seed) is the same world every controller got, so you can compare directly.
"""
import argparse
import os
from data.generate import episode
from data.scenarios import SCENARIOS

OUT = os.path.join(os.path.dirname(__file__), "human_datasets")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["keyboard", "waypoints"], default="keyboard")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="crowded")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-time", type=float, default=90.0)
    ap.add_argument("--varied", action="store_true", help="random arena size and time limit")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-gui", action="store_true", help="for tests only")
    a = ap.parse_args()
    row = episode((f"human_{a.mode}", a.scenario, "all", a.seed, a.out,
                   None if a.varied else a.max_time, not a.no_gui))
    print(f"{row['scenario']} seed {row['seed']}: {row['outcome']} in {row['steps']} steps "
          f"(true goal error {row['true_goal_error_m']} m) -> {a.out}/{row['file']}")


if __name__ == "__main__":
    main()
