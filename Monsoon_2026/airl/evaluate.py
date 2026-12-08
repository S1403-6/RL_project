"""
evaluate.py
===========
Evaluates expert / BC / GAIL / AIRL on identical seeded episodes (same start, goal and obstacle
layout for every method) for every scenario family, and writes the comparison.

    python evaluate.py --episodes 40

Scenarios: "original" (the old fixed (-12,0)->(12,0) episode), the training families
(left_right, right_left, vertical, diagonal, random; *new* seeds, so unseen start/goal/layouts)
and held-out families never used in training (fast_obstacles: 2x obstacle speed,
crowded: ~20 obstacles). Policies act deterministically (mean action).

Outputs: results/comparison/eval.json, eval_table.md, eval_comparison.png, and one table per method
         in results/<method>/<method>_eval.md (expert: results/comparison/expert_eval.md)

    python evaluate.py --tables-only     # rewrite the tables / plot from an existing eval.json
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

import airl_env as E
import paths

RESULTS = paths.RESULTS_COMPARISON
EVAL_SEED0 = 50_000
DEFAULT_POLICIES = dict(paths.BEST_MODELS)
# categorical slots in fixed order (validated palette); text stays in ink colours
COLORS = {"airl": "#2a78d6", "gail": "#eb6834", "bc": "#1baf7a", "expert": "#eda100"}
ORDER = ["airl", "gail", "bc", "expert"]


def run_episode(env, act_fn, seed, scenario):
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    speeds = []
    while True:
        obs, _, term, trunc, info = env.step(act_fn(obs, env))
        speeds.append(info["v"])
        if term or trunc:
            break
    success = info["goal_reached"]
    return dict(success=bool(success), collision=bool(info["collision"]), wall_hit=bool(info["wall_hit"]),
                timeout=bool(trunc), steps=int(info["t"]),
                spl=float(info["start_distance"] / max(info["path_length"], info["start_distance"])) if success else 0.0,
                min_clearance=float(info["min_clearance"]), mean_speed=float(np.mean(speeds)),
                final_dist=float(info["dist"]))


def _job(a):
    name, path, scenario, n = a
    import torch
    torch.set_num_threads(1)
    env = E.AirlNavEnv(scenario=scenario)
    if name == "expert":
        def act(obs, e):
            return e.expert_action()
    else:
        from stable_baselines3 import PPO
        model = PPO.load(path, device="cpu")

        def act(obs, e):
            return model.predict(obs, deterministic=True)[0]
    res = [run_episode(env, act, EVAL_SEED0 + i, scenario) for i in range(n)]
    env.close()
    return name, scenario, res


def summarise(res):
    ok = [r for r in res if r["success"]]
    m = lambda k, rs=res: float(np.mean([r[k] for r in rs])) if rs else float("nan")
    return dict(n=len(res), success=m("success"), collision=m("collision"), wall_hit=m("wall_hit"),
                timeout=m("timeout"), time_to_goal_s=m("steps", ok) * E.ACTION_REPEAT * E.DT if ok else float("nan"),
                spl=m("spl", ok), min_clearance=m("min_clearance"), mean_speed=m("mean_speed"))


def plot(table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = [m for m in ORDER if m in table]
    scen = [s for s in E.EVAL_SCENARIOS + ["ALL_train", "ALL_held_out"] if all(s in table[m] for m in methods)]
    ink, muted, grid = "#1f1f1e", "#6b6a64", "#e4e3dd"
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
    w = 0.8 / len(methods)
    x = np.arange(len(scen))
    for ax, key, title in ((axes[0], "success", "Goal reached (higher is better)"),
                           (axes[1], "collision", "Obstacle collision (lower is better)")):
        for i, m in enumerate(methods):
            vals = [table[m][s][key] for s in scen]
            bars = ax.bar(x + (i - (len(methods) - 1) / 2) * w, vals, w, color=COLORS[m], label=m.upper(),
                          edgecolor="white", linewidth=1.0)
            for b, v, s in zip(bars, vals, scen):        # label only the aggregate columns
                if s.startswith("ALL"):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=7, color=ink)
        ax.set_xticks(x)
        ax.set_xticklabels(scen, rotation=35, ha="right", fontsize=9, color=ink)
        ax.set_title(title, fontsize=11, color=ink, loc="left")
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(muted)
        ax.tick_params(colors=muted)
    axes[0].set_ylabel("rate over evaluation episodes", color=ink)
    axes[0].legend(frameon=False, ncol=len(methods), loc="upper left", bbox_to_anchor=(0, -0.28))
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--policies", nargs="*", default=None, help="name=path (default: bc, gail, airl best models)")
    ap.add_argument("--no-expert", action="store_true")
    ap.add_argument("--scenarios", nargs="+", default=E.EVAL_SCENARIOS)
    ap.add_argument("--out", default=os.path.join(RESULTS, "eval.json"))
    ap.add_argument("--tables-only", action="store_true", help="only rewrite tables / plot from --out")
    a = ap.parse_args()
    if a.tables_only:
        d = json.load(open(a.out))
        write_outputs(d["table"], d["episodes"], a.out)
        return
    pols = dict(p.split("=", 1) for p in a.policies) if a.policies is not None else DEFAULT_POLICIES
    pols = {k: v for k, v in pols.items() if os.path.exists(v)}
    jobs = [(nm, path, sc, a.episodes) for sc in a.scenarios for nm, path in pols.items()]
    if not a.no_expert:
        jobs += [("expert", "", sc, a.episodes) for sc in a.scenarios]
    t0, raw = time.time(), {}
    with mp.get_context("fork").Pool(a.procs) as pool:
        for k, (nm, sc, res) in enumerate(pool.imap_unordered(_job, jobs)):
            raw.setdefault(nm, {})[sc] = res
            print(f"[{k + 1}/{len(jobs)}] {nm:7s} {sc:15s} success {np.mean([r['success'] for r in res]):.2f} "
                  f"collision {np.mean([r['collision'] for r in res]):.2f}  ({time.time() - t0:.0f}s)", flush=True)
    table = {nm: {sc: summarise(r) for sc, r in per.items()} for nm, per in raw.items()}
    for nm, per in table.items():
        for su, fams in (("ALL_train", E.TRAIN_SCENARIOS), ("ALL_held_out", E.HELD_OUT_SCENARIOS)):
            rs = [x for f in fams if f in raw[nm] for x in raw[nm][f]]
            if rs:
                per[su] = summarise(rs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"table": table, "raw": raw, "episodes": a.episodes, "seed0": EVAL_SEED0}, open(a.out, "w"), indent=1)
    write_outputs(table, a.episodes, a.out)
    print("saved", a.out)


def write_outputs(table, episodes, out):
    paths.ensure_result_dirs()
    head = f"Evaluation: {episodes} seeded episodes per scenario (seeds {EVAL_SEED0}+), deterministic policies.\n\n"
    cols = ["success", "collision", "wall_hit", "timeout", "time_to_goal_s", "spl", "min_clearance"]
    lines = ["| method | scenario | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for nm in [m for m in ORDER if m in table]:
        for sc, m in table[nm].items():
            lines.append(f"| {nm} | {sc} | " + " | ".join(f"{m[c]:.2f}" for c in cols) + " |")
    md = "\n".join(lines)
    open(os.path.join(os.path.dirname(out), "eval_table.md"), "w").write(head + md + "\n")
    print(md)
    for nm in table:                                   # one table per method in results/<method>/
        rows = [ln for ln in lines[2:] if ln.startswith(f"| {nm} |")]
        open(os.path.join(paths.RESULT_DIRS.get(nm, RESULTS), f"{nm}_eval.md"), "w").write(
            f"# {nm.upper()} evaluation\n\n" + head + "\n".join(lines[:2] + rows) + "\n")
    plot(table, os.path.join(os.path.dirname(out), "eval_comparison.png"))


if __name__ == "__main__":
    main()
