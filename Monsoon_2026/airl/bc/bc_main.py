"""
bc/bc_main.py
=============
Runs the trained BC policy (bc/bc_policy.zip) in PyBullet (GUI by default) on one
episode and saves results/bc/bc_trajectory_<scenario>.png (trajectory, velocities, clearance).

    python bc/bc_main.py                                   # original (-12,0)->(12,0) episode
    python bc/bc_main.py --scenario random --seed 50003 --no-gui
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rollout_plot import main  # noqa: E402

if __name__ == "__main__":
    main("bc")
