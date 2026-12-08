"""
gail/main.py
============
Runs the trained GAIL policy (gail/gail_ppo_model_best.zip) in PyBullet (GUI by default) on one
episode and saves results/gail/gail_trajectory_<scenario>.png (trajectory, velocities, clearance).

    python gail/main.py                                   # original (-12,0)->(12,0) episode
    python gail/main.py --scenario random --seed 50003 --no-gui
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rollout_plot import main  # noqa: E402

if __name__ == "__main__":
    main("gail")
