"""Registry: make("dwa") returns a fresh controller."""
from controllers.do_nothing import DoNothing
from controllers.go_to_goal import GoToGoal, Lyapunov
from controllers.reactive import VFH, FollowTheGap, PotentialField
from controllers.cbf import CBFFilter
from controllers.velocity_obstacle import VO, RVO, HRVO, ORCA
from controllers.dwa import DWA
from controllers.predictive import LinearMPC, SFCMPC, NMPC, MPPI

CONTROLLERS = {
    "do_nothing": DoNothing, "go_to_goal": GoToGoal, "lyapunov": Lyapunov,
    "potential_field": PotentialField, "vfh": VFH, "follow_gap": FollowTheGap,
    "cbf": CBFFilter, "vo": VO, "rvo": RVO, "hrvo": HRVO, "orca": ORCA,
    "dwa": DWA, "mpc": LinearMPC, "sfc_mpc": SFCMPC, "nmpc": NMPC, "mppi": MPPI,
}

# People, driven through data/teleop.py (kept out of CONTROLLERS so benchmarks skip them)
from controllers.human import KeyboardDriver, WaypointDriver
HUMAN = {"human_keyboard": KeyboardDriver, "human_waypoints": WaypointDriver}


def make(name):
    return {**CONTROLLERS, **HUMAN}[name]()
