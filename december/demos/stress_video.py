"""Six random worlds with the EKF + escape setup, four successes and two failures.

    ../../.venv/bin/python -m demos.stress_video --dump   # simulate (needs pybullet)
    python3 demos/stress_video.py                         # draw (needs matplotlib)
"""
import csv
import json
import math
import sys

CASES = [("clustered", "success"), ("u_trap", "success"), ("moving_crowded", "success"),
         ("crossing", "success"), ("head_on", "collision"), ("moving_fast", "collision")]
DATA, VIDEO = "results/stress_cases.json", "results/stress_random.mp4"

if "--dump" in sys.argv:
    from evaluation.stress import episode
    rows = [r for r in csv.DictReader(open("results/stress.csv")) if r["setup"] == "ekf_escape"]
    out = []
    for scenario, wanted in CASES:
        seed = next(int(r["seed"]) for r in rows if r["scenario"] == scenario and r["outcome"] == wanted)
        row, run = episode(("ekf_escape", scenario, seed))
        out.append(dict(run, scenario=scenario, seed=seed))
        print(scenario, seed, row["outcome"])
    json.dump(out, open(DATA, "w"))
    sys.exit()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle

runs = json.load(open(DATA))
STRIDE, DT = 3, 0.05
fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), dpi=100)
panels = []
for ax, run in zip(axes.flat, runs):
    frames = run["frames"]
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-4.2, 4.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.add_patch(Rectangle((-5, -4), 10, 8, fill=False, lw=2))
    patches = []
    for i, (x, y, r) in enumerate(frames[0][6]):
        moving = math.dist((x, y), frames[-1][6][i][:2]) > 0.01
        if moving:
            patch = Circle((x, y), r, color="tab:orange")
        else:
            h = r / math.sqrt(2)
            patch = Rectangle((x - h, y - h), 2 * h, 2 * h, color="tab:red")
        ax.add_patch(patch)
        patches.append((patch, moving))
    ax.add_patch(Circle(run["goal"], 0.25, color="tab:green", alpha=0.5))
    line, = ax.plot([], [], color="tab:blue", lw=1.3)
    robot = Circle((0, 0), 0.22, color="tab:blue")
    ax.add_patch(robot)
    title = ax.set_title("")
    panels.append((run, patches, line, robot, title))
fig.suptitle("Random worlds, sensor data only: EKF + CBF with escape (red = static, orange = moving, 4.5x speed)")
fig.tight_layout()
fig.subplots_adjust(hspace=0.14)

longest = max(len(r["frames"]) for r in runs)
writer = FFMpegWriter(fps=30, bitrate=2500)
with writer.saving(fig, VIDEO, dpi=100):
    for k in list(range(0, longest, STRIDE)) + [longest - 1] * 60:
        for run, patches, line, robot, title in panels:
            i = min(k, len(run["frames"]) - 1)
            f = run["frames"][i]
            for (patch, moving), (x, y, r) in zip(patches, f[6]):
                if moving:
                    patch.center = (x, y)
            line.set_data([p[0] for p in run["frames"][:i + 1]], [p[1] for p in run["frames"][:i + 1]])
            robot.center = (f[0], f[1])
            done = i == len(run["frames"]) - 1
            title.set_text(f"{run['scenario']}  t={(i + 1) * DT:.1f}s" + (f"  {run['outcome'].upper()}" if done else ""))
            title.set_color({"success": "green", "collision": "red"}.get(run["outcome"], "black") if done else "black")
        writer.grab_frame()
    fig.savefig("results/stress_random.png")
print("saved", VIDEO)
