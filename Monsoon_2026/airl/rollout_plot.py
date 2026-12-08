"""
rollout_plot.py
===============
Shared by airl/airl_main.py, gail/main.py and bc/bc_main.py: runs a trained policy in PyBullet
(GUI by default) on one episode and saves a 3-panel figure (trajectory with the obstacle tracks,
commanded (v, omega), goal distance / obstacle clearance over time) to results/<method>/.

    python rollout_plot.py --method airl                              # original (-12,0)->(12,0) episode
    python rollout_plot.py --method gail --scenario random --seed 50003 --no-gui

The policy only receives the 32-D camera features; everything else plotted here is privileged
simulator state used for visualisation.
"""
import argparse
import os
import time

import numpy as np

import airl_env as E

ROOT = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
ROBOT_C, OBST_C, GOAL_C, ALT_C = "#2a78d6", "#e34948", "#008300", "#eb6834"


def run_and_plot(model_path, label, out_png, scenario="original", seed=50_000, gui=True, show=False):
    from stable_baselines3 import PPO
    model = PPO.load(model_path, device="cpu")
    env = E.AirlNavEnv(scenario=scenario, render_gui=gui)
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    if gui:
        import pybullet as p
        p.resetDebugVisualizerCamera(cameraDistance=22, cameraYaw=0, cameraPitch=-75, cameraTargetPosition=[0, 0, 0],
                                     physicsClientId=env.cid)
    traj, obst, acts, dists, clears = [env.robot_pos.copy()], [np.asarray(env.obstacles)[:, :2].copy()], [], [], []
    while True:
        action = model.predict(obs, deterministic=True)[0]
        obs, _, term, trunc, info = env.step(action)
        traj.append(info["robot_pos"])
        obst.append(np.asarray(env.obstacles)[:, :2].copy())
        acts.append((info["v"], info["omega"]))
        dists.append(info["dist"])
        clears.append(info["min_obstacle_distance"] - E.COLLISION_THRESHOLD)
        if gui:
            time.sleep(E.ACTION_REPEAT * E.DT)
        if term or trunc:
            break
    goal, start = env.goal.copy(), np.asarray(env.sc["start"][:2])
    env.close()
    outcome = ("GOAL REACHED" if info["goal_reached"] else "COLLISION" if info["collision"]
               else "WALL HIT" if info["wall_hit"] else "TIMEOUT")
    t_s = info["t"] * E.ACTION_REPEAT * E.DT
    print(f"[{label}] scenario {scenario} seed {seed}: {outcome} after {t_s:.1f} s, final distance "
          f"{info['dist']:.2f} m, min clearance {min(clears):.2f} m, path {info['path_length']:.1f} m")

    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    traj, obst, acts = np.array(traj), np.array(obst), np.array(acts)
    t = np.arange(len(acts)) * E.ACTION_REPEAT * E.DT
    fig, ax = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    a0 = ax[0]
    a0.add_patch(plt.Rectangle((-E.ARENA_HALF_LENGTH, -E.ARENA_HALF_WIDTH), 2 * E.ARENA_HALF_LENGTH,
                               2 * E.ARENA_HALF_WIDTH, fill=False, edgecolor=MUTED, linewidth=1.5))
    for k in range(obst.shape[1]):
        a0.plot(obst[:, k, 0], obst[:, k, 1], color=OBST_C, alpha=0.35, linewidth=1)
        a0.scatter(obst[-1, k, 0], obst[-1, k, 1], s=40, marker="s", color=OBST_C, edgecolor="white", linewidth=1,
                   zorder=3, label="obstacle (final position)" if k == 0 else None)
    a0.plot(traj[:, 0], traj[:, 1], color=ROBOT_C, linewidth=2, label=f"{label} robot path", zorder=4)
    a0.scatter(*start, s=80, color=ROBOT_C, edgecolor="white", zorder=5, label="start")
    a0.add_patch(plt.Circle(goal, E.GOAL_THRESHOLD, color=GOAL_C, alpha=0.9, zorder=5, label="goal"))
    a0.set_xlim(-E.ARENA_HALF_LENGTH - 0.5, E.ARENA_HALF_LENGTH + 0.5)
    a0.set_ylim(-E.ARENA_HALF_WIDTH - 0.5, E.ARENA_HALF_WIDTH + 0.5)
    a0.set_aspect("equal")
    a0.set_title(f"{label} trajectory ({scenario}, seed {seed}): {outcome} in {t_s:.1f} s", loc="left", color=INK)
    a0.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.06), ncol=4)

    ax[1].plot(t, acts[:, 0], color=ROBOT_C, linewidth=2, label="v [m/s]")
    ax[1].plot(t, acts[:, 1], color=ALT_C, linewidth=2, label="omega [rad/s]")
    ax[1].set_title("Commanded velocities", loc="left", color=INK)
    ax[1].legend(frameon=False, fontsize=8)
    ax[2].plot(t, dists, color=GOAL_C, linewidth=2, label="distance to goal [m]")
    ax[2].plot(t, clears, color=OBST_C, linewidth=2, label="obstacle clearance [m]")
    ax[2].axhline(0, color=MUTED, linewidth=1, linestyle="--")
    ax[2].set_title("Goal distance and obstacle clearance", loc="left", color=INK)
    ax[2].legend(frameon=False, fontsize=8)
    for a in ax[1:]:
        a.set_xlabel("time [s]", color=INK)
        a.grid(color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=MUTED)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    print("saved", out_png)
    if show:
        plt.show()
    plt.close()
    return info


def main(method="airl", argv=None):
    import paths
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default=method, choices=list(paths.BEST_MODELS))
    ap.add_argument("--model", default=None, help="default: the method's best model")
    ap.add_argument("--scenario", default="original", choices=E.EVAL_SCENARIOS)
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--out", default=None, help="default: results/<method>/<method>_trajectory_<scenario>.png")
    a = ap.parse_args(argv)
    model = a.model or paths.BEST_MODELS[a.method]
    out = a.out or os.path.join(paths.RESULT_DIRS[a.method], f"{a.method}_trajectory_{a.scenario}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    run_and_plot(model, a.method.upper(), out, a.scenario, a.seed, gui=not a.no_gui)


if __name__ == "__main__":
    main()
