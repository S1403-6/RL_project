"""Draw results/ekf_runs.json (from demos.ekf_demo) as a video. Run with a python that has matplotlib."""
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle

with open("results/ekf_runs.json") as f:
    data = json.load(f)
STRIDE, DT = 8, 0.05
runs = [("Encoders + gyro only", data["odometry"]), ("With EKF (lidar on walls)", data["ekf"])]
points = data["waypoints"]

fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), dpi=100)
panels = []
for ax, (title, run) in zip(axes, runs):
    ax.set_title(title, fontsize=13)
    ax.set_xlim(-5.3, 5.3)
    ax.set_ylim(-4.3, 4.3)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((-5, -4), 10, 8, fill=False, lw=2))
    for x, y, h in data["obstacles"]:
        ax.add_patch(Rectangle((x - h, y - h), 2 * h, 2 * h, color="tab:red"))
    for x, y in set(map(tuple, points)):
        ax.add_patch(Circle((x, y), 0.25, color="tab:green", alpha=0.3))
    true_line, = ax.plot([], [], color="tab:blue", lw=1.4, label="where it really is")
    est_line, = ax.plot([], [], color="tab:orange", lw=1.4, ls="--", label="where it thinks it is")
    robot = Circle((0, 0), 0.2, color="tab:blue")
    ghost = Circle((0, 0), 0.2, fill=False, color="tab:orange", lw=2)
    ax.add_patch(robot)
    ax.add_patch(ghost)
    goal, = ax.plot([], [], marker="*", color="green", ms=18, ls="")
    text = ax.text(0.5, -0.11, "", transform=ax.transAxes, ha="center", fontsize=11)
    panels.append((run, true_line, est_line, robot, ghost, goal, text))
axes[0].legend(loc="upper left", fontsize=9)
fig.suptitle("Lyapunov + CBF driving on sensor data only (8 steps per frame, 12x speed)")
fig.tight_layout()

writer = FFMpegWriter(fps=30, bitrate=2500)
longest = max(len(r["frames"]) for _, r in runs)
with writer.saving(fig, "results/ekf_compare.mp4", dpi=100):
    for k in list(range(0, longest, STRIDE)) + [longest - 1] * 90:
        for run, true_line, est_line, robot, ghost, goal, text in panels:
            frames = run["frames"]
            i = min(k, len(frames) - 1)
            f = frames[i]
            tail = frames[max(0, i - 500):i + 1]        # last 25 s of path
            true_line.set_data([p[0] for p in tail], [p[1] for p in tail])
            est_line.set_data([p[3] for p in tail], [p[4] for p in tail])
            robot.center, ghost.center = (f[0], f[1]), (f[3], f[4])
            done = i == len(frames) - 1
            reached = len(run["arrivals"]) if done else f[6]
            goal.set_data([points[f[6] % len(points)][0]], [points[f[6] % len(points)][1]])
            status = f"   {run['outcome'].upper()}" if done else ""
            text.set_text(f"t = {(i + 1) * DT:5.1f} s    position error {math.dist(f[:2], f[3:5]) * 100:5.1f} cm"
                          f"    goals {reached}/{len(points)}{status}")
        writer.grab_frame()
    fig.savefig("results/ekf_compare.png")
print("saved results/ekf_compare.mp4")
