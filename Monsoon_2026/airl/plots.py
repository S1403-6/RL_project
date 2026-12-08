"""
plots.py
========
Training curves of AIRL vs GAIL from their metrics CSVs -> results/comparison/training_curves.png,
and the BC loss curve (if bc/train_imitation.py wrote one) -> results/bc/bc_training_curve.png

    python plots.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import paths  # noqa: E402

LOGS = {"AIRL": (paths.AIRL_METRICS, "#2a78d6"), "GAIL": (paths.GAIL_METRICS, "#eb6834")}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def main():
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    panels = [("success", "Training success (rolling 100 episodes)"),
              ("collision", "Training collisions (rolling 100 episodes)"),
              ("gap", "Discriminator gap D(expert) - D(policy)")]
    for name, (path, color) in LOGS.items():
        if not os.path.exists(path):
            continue
        rows = list(csv.DictReader(open(path)))
        x = [int(r["timesteps"]) / 1e6 for r in rows]
        series = {"success": [float(r["success"]) for r in rows], "collision": [float(r["collision"]) for r in rows],
                  "gap": [float(r["D_expert"]) - float(r["D_policy"]) for r in rows]}
        for a, (key, _) in zip(ax, panels):
            a.plot(x, series[key], color=color, linewidth=2, label=name)
            a.annotate(name, (x[-1], series[key][-1]), xytext=(4, 0), textcoords="offset points", color=INK,
                       fontsize=9, va="center")
    for a, (_, title) in zip(ax, panels):
        a.set_title(title, loc="left", color=INK, fontsize=11)
        a.set_xlabel("environment steps [millions]", color=INK)
        a.grid(color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=MUTED)
    ax[0].set_ylim(0, 1)
    ax[1].set_ylim(0, 1)
    ax[0].legend(frameon=False)
    plt.tight_layout()
    paths.ensure_result_dirs()
    out = os.path.join(paths.RESULTS_COMPARISON, "training_curves.png")
    plt.savefig(out, dpi=140)
    plt.close()
    print("saved", out)
    if os.path.exists(paths.BC_METRICS):
        rows = list(csv.DictReader(open(paths.BC_METRICS)))
        fig, a = plt.subplots(figsize=(6, 4))
        ep = [int(r["epoch"]) for r in rows]
        a.plot(ep, [float(r["train_mse"]) for r in rows], color="#1baf7a", linewidth=2, label="train")
        a.plot(ep, [float(r["val_mse"]) for r in rows], color=INK, linewidth=2, linestyle="--", label="validation")
        a.set_title("BC action MSE per epoch", loc="left", color=INK, fontsize=11)
        a.set_xlabel("epoch", color=INK)
        a.grid(color=GRID, linewidth=0.8)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.legend(frameon=False)
        plt.tight_layout()
        out = os.path.join(paths.RESULTS_BC, "bc_training_curve.png")
        plt.savefig(out, dpi=140)
        plt.close()
        print("saved", out)


if __name__ == "__main__":
    main()
