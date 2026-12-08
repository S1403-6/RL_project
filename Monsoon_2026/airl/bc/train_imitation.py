"""
bc/train_imitation.py
=====================
Behavioural cloning (BC) on the expert demonstrations: the baseline, and the warm start of the
PPO policy for both AIRL and GAIL.

    python bc/train_imitation.py --epochs 60

The policy is the same SB3 PPO MlpPolicy used by AIRL/GAIL (pi: 256-256 tanh, Gaussian head);
only its actor (mean network) is fitted, with an MSE loss on the normalized expert actions.
Validation uses held-out *episodes*; the best epoch is saved to bc/bc_policy.zip,
the per-epoch losses to results/bc/bc_training_metrics.csv.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

import paths  # noqa: E402
from adversarial_trainer import BC_PATH, DEMO_PATH, SpaceEnv, actor_parameters, load_stats, make_ppo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=BC_PATH)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metrics", default=paths.BC_METRICS)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    d = np.load(DEMO_PATH)
    mean, std = load_stats()
    X = torch.as_tensor((d["observations"] - mean) / std)
    Y = torch.as_tensor(d["actions_normalized"])
    ep = d["episode_ids"]
    val_eps = rng.choice(np.unique(ep), size=max(1, len(np.unique(ep)) // 10), replace=False)
    val = torch.as_tensor(np.isin(ep, val_eps))
    Xtr, Ytr, Xva, Yva = X[~val], Y[~val], X[val], Y[val]
    print(f"BC on {len(Xtr)} train / {len(Xva)} val transitions ({len(val_eps)} validation episodes)")

    model = make_ppo(SpaceEnv(), seed=a.seed)
    pol = model.policy
    params = [p_ for p_ in actor_parameters(pol) if p_ is not pol.log_std]
    opt = torch.optim.Adam(params, lr=a.lr)
    steps = max(1, len(Xtr) // a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * steps)

    def mean_action(x):
        return pol.action_net(pol.mlp_extractor.forward_actor(pol.extract_features(x)))

    best = np.inf
    os.makedirs(os.path.dirname(a.metrics), exist_ok=True)
    log = open(a.metrics, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["epoch", "train_mse", "val_mse"])
    for e in range(a.epochs):
        perm = torch.randperm(len(Xtr))
        tl = 0.0
        for i in range(steps):
            b = perm[i * a.batch:(i + 1) * a.batch]
            loss = F.mse_loss(mean_action(Xtr[b]), Ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() / steps
        with torch.no_grad():
            vl = F.mse_loss(mean_action(Xva), Yva).item()
        writer.writerow([e + 1, f"{tl:.5f}", f"{vl:.5f}"])
        log.flush()
        if vl < best:
            best = vl
            model.save(a.out)
        if (e + 1) % 5 == 0 or e == 0:
            print(f"epoch {e + 1:3d}/{a.epochs}  train MSE {tl:.4f}  val MSE {vl:.4f}", flush=True)
    log.close()
    print(f"best val MSE {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
