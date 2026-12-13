"""Same world, both experts: examples where they succeed and fail.

    python3 demos/expert_examples.py        # -> results/expert_examples.mp4
"""
import csv
import gzip
import json
import math
import tarfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle

EXPERTS = [("lyapunov_memoryless", "A*", "tab:blue"), ("lyapunov_edge", "no A*", "tab:purple")]
CASES = [("both succeed", True, True), ("only A* fails", False, True),
         ("only no-A* fails", True, False), ("both fail", False, False)]
panels_data = []
for kind in ("static", "moving"):
    sets = []
    for expert, _, _ in EXPERTS:
        name = f"{kind}_samesize_{expert}"
        path = f"data/datasets_lyapunov/{name}/{name}"
        rows = {(r["scenario"], int(r["seed"])): r for r in csv.DictReader(open(path + ".manifest.csv"))}
        sets.append((name, path + ".tar", rows))
    shared = sorted(sets[0][2].keys() & sets[1][2].keys(), key=lambda k: (k[1], k[0]))
    chosen = []
    for label, a_ok, e_ok in CASES:
        match = [k for k in shared if (sets[0][2][k]["outcome"] == "success") == a_ok
                 and (sets[1][2][k]["outcome"] == "success") == e_ok]
        if a_ok and e_ok:             # a hard one: the longest detour among the first 300
            match = sorted(match[:300], key=lambda k: -int(sets[0][2][k]["steps"]))
        chosen.append((label, match[0] if match else None, len(match)))
    loaded = []
    for name, tar_path, manifest in sets:
        with tarfile.open(tar_path) as tar:
            runs = {}
            for _, key, _ in chosen:
                if key:
                    file = f"{name}/{manifest[key]['file']}"
                    runs[key] = ([json.loads(x) for x in gzip.decompress(tar.extractfile(file).read()).splitlines()],
                                 manifest[key])
            loaded.append(runs)
    for label, key, count in chosen:
        panels_data.append((kind, label, key, count, [r.get(key) for r in loaded]))
    print(kind, [(label, key, f"{count} of {len(shared)} shared worlds") for label, key, count in chosen])

fig, axes = plt.subplots(2, 4, figsize=(19, 9), dpi=100)
panels = []
for ax, (kind, label, key, count, runs) in zip(axes.flat, panels_data):
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-4.2, 4.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if not key:
        ax.set_title(f"{kind}: {label}: no such world")
        continue
    ax.add_patch(Rectangle((-5, -4), 10, 8, fill=False, lw=2))
    longest = max((r[0] for r in runs), key=len)
    first = longest[0]["truth"]["obstacles"]
    shapes = []
    for o in first:
        if o[4] > 0.3:                # static box, side 0.5
            ax.add_patch(Rectangle((o[0] - 0.25, o[1] - 0.25), 0.5, 0.5, color="tab:red"))
            shapes.append(None)
        else:
            shapes.append(ax.add_patch(Circle(o[:2], o[4], color="tab:orange")))
    goal = [float(v) for v in runs[0][1]["goal"].split()]
    ax.add_patch(Circle(goal, 0.25, color="tab:green", alpha=0.6))
    robots = []
    for (rows, info), (_, short, color) in zip(runs, EXPERTS):
        line, = ax.plot([], [], color=color, lw=1.4)
        robots.append((rows, info, short, line, ax.add_patch(Circle(rows[0]["truth"]["pose"][:2], 0.2, color=color, alpha=0.85))))
    title = ax.set_title("", fontsize=10)
    panels.append((kind, label, key, longest, shapes, robots, title))
fig.suptitle("Same world, both experts: blue = A*, purple = no A* (top: static boxes, bottom: moving), 4.5x speed")
fig.tight_layout()
fig.subplots_adjust(hspace=0.18, top=0.9)

total = max(len(p[3]) for p in panels)
writer = FFMpegWriter(fps=30, bitrate=3500)
with writer.saving(fig, "results/expert_examples.mp4", dpi=100):
    for k in list(range(0, total, 3)) + [total - 1] * 120:
        for kind, label, key, longest, shapes, robots, title in panels:
            now = longest[min(k, len(longest) - 1)]["truth"]["obstacles"]
            for patch, o in zip(shapes, now):
                if patch:
                    patch.center = (o[0], o[1])
            words = []
            for rows, info, short, line, robot in robots:
                i = min(k, len(rows) - 1)
                line.set_data([r["truth"]["pose"][0] for r in rows[:i + 1]], [r["truth"]["pose"][1] for r in rows[:i + 1]])
                robot.center = rows[i]["truth"]["pose"][:2]
                words.append(f"{short}: {info['outcome'] if k >= len(rows) - 1 else '...'}")
            title.set_text(f"{label}  ({key[0]} {key[1]})\n" + "    ".join(words))
        writer.grab_frame()
    fig.savefig("results/expert_examples.png")
print("saved results/expert_examples.mp4")
