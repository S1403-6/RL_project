"""
simulate.py
===========
Shared live PyBullet simulation used by airl/simulate_airl.py, gail/simulate_gail.py and
bc/simulate_bc.py: the blue robot drives from different start points to different goals (green
sphere) while avoiding the moving red obstacles.

    python airl/simulate_airl.py                             # one episode per scenario family, GUI
    python airl/simulate_airl.py --scenarios random diagonal --episodes 3
    python airl/simulate_airl.py --start -10 -5 --goal 12 6  # your own start / goal (x y, metres)
    python airl/simulate_airl.py --speed 2                   # 2x real time
    python airl/simulate_airl.py --video results/airl/airl_demo.mp4   # also record an mp4 (needs ffmpeg)
    python airl/simulate_airl.py --no-gui                    # headless, just print the results
    python simulate.py --method gail ...                     # same as gail/simulate_gail.py

Arena: x in [-16, 16], y in [-8, 8]. The policy only sees the 32-D camera features; the drawn
path, start marker and labels are for display only.
"""
import argparse
import os
import time

import numpy as np
import pybullet as p

import airl_env as E
import paths
SCENARIOS = ["original", "left_right", "right_left", "vertical", "diagonal", "random", "fast_obstacles", "crowded"]


def outcome_of(info):
    if info["goal_reached"]:
        return "GOAL REACHED", [0, 0.6, 0]
    if info["collision"]:
        return "COLLISION", [0.9, 0, 0]
    if info["wall_hit"]:
        return "WALL HIT", [0.9, 0.4, 0]
    return "TIMEOUT", [0.5, 0.5, 0.5]


def run_episode(env, model, seed, scenario, start=None, goal=None, gui=True, speed=1.0, title=""):
    obs, _ = env.reset(seed=seed, options={"scenario": scenario, "start": start, "goal": goal})
    c = env.cid
    s, g = np.asarray(env.sc["start"][:2]), env.goal
    if gui:
        p.removeAllUserDebugItems(physicsClientId=c)
        # start marker (blue cross), goal label, start -> goal straight line, title
        for d in ((0.5, 0.5), (0.5, -0.5)):
            p.addUserDebugLine([s[0] - d[0], s[1] - d[1], 0.05], [s[0] + d[0], s[1] + d[1], 0.05], [0, 0, 1], 4,
                               physicsClientId=c)
        p.addUserDebugText("START", [s[0], s[1], 1.2], [0, 0, 1], 1.4, physicsClientId=c)
        p.addUserDebugText("GOAL", [g[0], g[1], 1.8], [0, 0.6, 0], 1.4, physicsClientId=c)
        p.addUserDebugLine([s[0], s[1], 0.03], [g[0], g[1], 0.03], [0.6, 0.6, 0.6], 1, physicsClientId=c)
        p.addUserDebugText(title, [-15.5, 9.5, 0.1], [0, 0, 0], 1.6, physicsClientId=c)
    prev = env.robot_pos.copy()
    while True:
        action = model.predict(obs, deterministic=True)[0]
        obs, _, term, trunc, info = env.step(action)
        if gui:
            cur = info["robot_pos"]
            p.addUserDebugLine([prev[0], prev[1], 0.08], [cur[0], cur[1], 0.08], [0.1, 0.4, 1.0], 3,
                               physicsClientId=c)              # robot trail
            prev = np.array(cur)
            time.sleep(E.ACTION_REPEAT * E.DT / speed)
        if term or trunc:
            break
    text, colour = outcome_of(info)
    t_s = info["t"] * E.ACTION_REPEAT * E.DT
    if gui:
        r = info["robot_pos"]
        p.addUserDebugText(f"{text} ({t_s:.1f} s)", [r[0], r[1], 2.5], colour, 2.0, physicsClientId=c)
    print(f"{title:38s} start ({s[0]:6.1f},{s[1]:5.1f}) -> goal ({g[0]:6.1f},{g[1]:5.1f}) | {text:12s} "
          f"{t_s:5.1f} s | path {info['path_length']:5.1f} m | min clearance {info['min_clearance']:.2f} m",
          flush=True)
    return info


def main(method="airl", argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default=method, choices=list(paths.BEST_MODELS))
    ap.add_argument("--model", default=None, help="default: the method's best model")
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS, choices=SCENARIOS)
    ap.add_argument("--episodes", type=int, default=1, help="episodes per scenario")
    ap.add_argument("--seed", type=int, default=50_000, help="first seed (evaluation seeds are 50000+)")
    ap.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"), help="custom start point")
    ap.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"), help="custom goal point")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds to show each result")
    ap.add_argument("--video", default=None, help="record an mp4 of the GUI")
    ap.add_argument("--no-gui", action="store_true")
    a = ap.parse_args(argv)
    if (a.start is None) != (a.goal is None):
        ap.error("--start and --goal must be given together")

    from stable_baselines3 import PPO
    model = PPO.load(a.model or paths.BEST_MODELS[a.method], device="cpu")
    label = a.method.upper()
    gui = not a.no_gui
    env = E.AirlNavEnv(render_gui=gui)
    if gui:
        p.resetDebugVisualizerCamera(cameraDistance=24, cameraYaw=0, cameraPitch=-70, cameraTargetPosition=[0, 0, 0],
                                     physicsClientId=env.cid)
        if a.video:
            p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, a.video, physicsClientId=env.cid)

    if a.start is not None:
        runs = [("random", a.seed + i, a.start, a.goal) for i in range(a.episodes)]
    else:
        runs = [(sc, a.seed + i, None, None) for sc in a.scenarios for i in range(a.episodes)]

    results = []
    try:
        for k, (sc, seed, s, g) in enumerate(runs):
            name = "custom" if s is not None else sc
            info = run_episode(env, model, seed, sc, s, g, gui, a.speed,
                               title=f"{label} | {name} | seed {seed} ({k + 1}/{len(runs)})")
            results.append(info)
            if gui:
                time.sleep(a.pause)
    except p.error:
        print("GUI window closed")
    finally:
        env.close()
    if results:
        n = len(results)
        print(f"\n{label}: goal reached {sum(r['goal_reached'] for r in results)}/{n}, "
              f"collisions {sum(r['collision'] for r in results)}/{n}, "
              f"wall hits {sum(r['wall_hit'] for r in results)}/{n}")


if __name__ == "__main__":
    main()
