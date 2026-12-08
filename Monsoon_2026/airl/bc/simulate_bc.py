"""
bc/simulate_bc.py
=================
Live PyBullet simulation of the trained BC policy with different start points, goals and the
moving obstacles (the code is shared: ../simulate.py).

    python bc/simulate_bc.py                              # one episode per scenario family, GUI
    python bc/simulate_bc.py --scenarios random diagonal --episodes 3
    python bc/simulate_bc.py --start -10 -5 --goal 12 6   # your own start / goal (x y, metres)
    python bc/simulate_bc.py --speed 2 --video results/bc/bc_demo.mp4
    python bc/simulate_bc.py --no-gui
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulate import main  # noqa: E402

if __name__ == "__main__":
    main("bc")
