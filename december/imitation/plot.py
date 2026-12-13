"""Loss and evaluation curves for every run.     python3 imitation/plot.py   (needs matplotlib)

Reads imitation/runs/<name>/{train,val}.csv -> imitation/results/*.png. One line per run,
coloured by method.
"""
import csv
import glob
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
COLOURS = {"bc": "tab:green", "gail": "tab:blue", "airl": "tab:red"}
SHEETS = {
    "losses": ("train", [("disc_loss", "discriminator loss (train)"), ("disc_accuracy", "discriminator accuracy"),
                         ("policy_loss", "policy loss (PPO)"), ("value_loss", "value loss"),
                         ("train_action_mse", "action error, train steps"), ("val_action_mse", "action error, validation"),
                         ("reward", "mean reward (not comparable)"), ("action_std", "exploration std")]),
    "validation": ("val", [("success", "success rate"), ("collision", "collision rate"), ("timeout", "timeout rate"),
                           ("spl", "success weighted by path length"), ("time_s", "time to goal (s)"),
                           ("min_clearance_m", "closest approach (m)"), ("turn_change", "change in w per step"),
                           ("val_nll", "validation NLL of expert actions"), ("disc_val_loss", "discriminator loss (validation)")]),
}


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def draw(name, source, panels, runs, x_key, pick, title):
    columns = 3
    fig, axes = plt.subplots(-(-len(panels) // columns), columns, figsize=(17, 3.6 * -(-len(panels) // columns)))
    for ax, (key, label) in zip(axes.flat, panels):
        for run, rows in runs:
            algo = run.split("_")[0]
            points = [(float(r[x_key]), float(r[key])) for r in rows if r.get(key) not in (None, "")]
            if points and pick(algo):
                ax.plot(*zip(*points), color=COLOURS.get(algo, "gray"), lw=1, alpha=0.8, label=algo)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(x_key)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles = {l: h for ax in axes.flat for h, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", name), dpi=110)
    plt.close(fig)
    print("saved imitation/results/" + name)


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for sheet, (source, panels) in SHEETS.items():
        runs = [(os.path.basename(os.path.dirname(p)), read(p))
                for p in sorted(glob.glob(os.path.join(HERE, "runs", "*", source + ".csv")))]
        runs = [r for r in runs if not r[0].startswith("pilot")]
        draw(f"curves_{sheet}.png", source, panels, runs, "steps", lambda a: a != "bc",
             f"GAIL and AIRL: {sheet} against simulator steps")
    # behaviour cloning has epochs, not simulator steps
    bc = [(os.path.basename(os.path.dirname(p)), read(p)) for p in glob.glob(os.path.join(HERE, "runs", "bc_*", "train.csv"))]
    if bc:
        draw("curves_bc.png", "train", [("train_loss", "training loss (action MSE)"), ("val_loss", "validation loss (action MSE)")],
             bc, "iteration", lambda a: True, "Behaviour cloning: loss per epoch")
