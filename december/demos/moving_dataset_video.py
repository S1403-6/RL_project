"""Successes (top row) and collisions (bottom row) from the moving-obstacle dataset.

    python3 demos/moving_dataset_video.py <unpacked dataset folder> <out.mp4>
"""
import csv
import gzip
import json
import math
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle

SCENARIOS = ["moving_crowded", "moving_fast", "crossing", "head_on"]
folder, out = sys.argv[1], sys.argv[2]
manifest = sorted(csv.DictReader(open(folder + "/manifest.csv")), key=lambda r: int(r["seed"]))
def has_obstacles(r):
    return bool(json.loads(gzip.open(folder + "/" + r["file"], "rt").readline())["truth"]["obstacles"])


cases = [next(r for r in manifest if r["scenario"] == s and r["outcome"] == o and int(r["steps"]) >= 40
              and has_obstacles(r))
         for o in ("success", "collision") for s in SCENARIOS]

fig, axes = plt.subplots(2, 4, figsize=(18, 8.4), dpi=100)
panels = []
for ax, case in zip(axes.flat, cases):
    rows = [json.loads(line) for line in gzip.open(folder + "/" + case["file"], "rt")]
    frames = [(r["truth"]["pose"], r["truth"]["obstacles"]) for r in rows]
    last_pose, last_obs = frames[-1]                  # the moment after the final command
    end = rows[-1]["next_input"]["odom_pose"]
    frames.append((end, [[x + vx * 0.05, y + vy * 0.05, vx, vy, r] for x, y, vx, vy, r in last_obs]))
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-4.2, 4.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.add_patch(Rectangle((-5, -4), 10, 8, fill=False, lw=2))
    ax.add_patch(Circle([float(v) for v in case["goal"].split()], 0.25, color="tab:green", alpha=0.6))
    obstacles = [ax.add_patch(Circle((o[0], o[1]), o[4], color="tab:orange")) for o in frames[0][1]]
    line, = ax.plot([], [], color="tab:blue", lw=1.3)
    robot = ax.add_patch(Circle(frames[0][0][:2], 0.22, color="tab:blue"))
    title = ax.set_title("", fontsize=11)
    panels.append((case, frames, obstacles, line, robot, title))
fig.suptitle("Moving obstacles: success (top row) and collision (bottom row), 4.5x speed")
fig.tight_layout()

longest = max(len(p[1]) for p in panels)
writer = FFMpegWriter(fps=30, bitrate=3000)
with writer.saving(fig, out, dpi=100):
    for k in list(range(0, longest, 3)) + [longest - 1] * 90:
        for case, frames, obstacles, line, robot, title in panels:
            i = min(k, len(frames) - 1)
            pose, now = frames[i]
            for patch, o in zip(obstacles, now):
                patch.center = (o[0], o[1])
            line.set_data([f[0][0] for f in frames[:i + 1]], [f[0][1] for f in frames[:i + 1]])
            robot.center = pose[:2]
            done = i == len(frames) - 1
            color = {"success": "green", "collision": "red"}[case["outcome"]]
            robot.set_color(color if done else "tab:blue")
            title.set_text(f"{case['scenario']}  t={i * 0.05:.1f}s" + (f"  {case['outcome'].upper()}" if done else ""))
            title.set_color(color if done else "black")
        writer.grab_frame()
    fig.savefig(out.replace(".mp4", ".png"))
print([(c["scenario"], c["seed"], c["outcome"]) for c in cases])
