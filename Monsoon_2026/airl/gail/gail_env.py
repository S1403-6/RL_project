"""
gail_env.py
===========
GAIL uses exactly the same PyBullet environment as AIRL (../airl_env.py): arena, robot,
15 dynamic obstacles, camera + CNNFeatureExtractor, randomized start/goal scenarios.
This module re-exports it so GAIL code can `from gail_env import GailNavEnv`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from airl_env import *  # noqa: E402,F401,F403
from airl_env import AirlNavEnv as GailNavEnv  # noqa: E402,F401
