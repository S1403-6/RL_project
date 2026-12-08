"""
airl/simulate_airl.py
=====================
Live PyBullet simulation of the trained AIRL policy with different start points, goals and the
moving obstacles (the code is shared: ../simulate.py).

    python airl/simulate_airl.py                              # one episode per scenario family, GUI
    python airl/simulate_airl.py --scenarios random diagonal --episodes 3
    python airl/simulate_airl.py --start -10 -5 --goal 12 6   # your own start / goal (x y, metres)
    python airl/simulate_airl.py --speed 2 --video results/airl/airl_demo.mp4
    python airl/simulate_airl.py --no-gui
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulate import main  # noqa: E402

if __name__ == "__main__":
    main("airl")
