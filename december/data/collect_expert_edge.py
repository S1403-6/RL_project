"""Same datasets as collect_expert.py, from the expert without route search.

    ../../.venv/bin/python -m data.collect_expert_edge --total 1000
"""
import argparse
import os
import data.collect_expert as c
from controllers import CONTROLLERS
from controllers.lyapunov_edge import LyapunovEdge

c.EXPERT = "lyapunov_edge"
c.CONTROLLERS[c.EXPERT] = LyapunovEdge
c.SETS = {name.replace("lyapunov_memoryless", c.EXPERT): value for name, value in c.SETS.items()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=1000)
    args = parser.parse_args()
    for name in c.SETS:
        c.collect(name, args.total, max(1, os.cpu_count() - 2))
    print("ALL DONE")
