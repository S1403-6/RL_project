"""One dataset per expert and environment, moved to Google Drive when finished.

    python -m data.collect        # safe to stop and rerun

dataset = data/datasets/<env>_<expert>/ -> <env>_<expert>.tar -> gdrive:rl/gail_airl/
rclone deletes the local file only after the transfer is verified.
"""
import argparse
import collections
import csv
import glob
import os
import shutil
import subprocess
import tarfile
import time
from multiprocessing import Pool
from data.generate import episode, DEFAULT_OUT
from data.scenarios import STATIC, MOVING, INTERCEPT

TARGET = 70_000          # steps from successful episodes per dataset
EXPERTS = ["vfh", "dwa", "orca", "cbf", "mpc", "mppi", "vo", "rvo", "hrvo",
           "potential_field", "follow_gap", "sfc_mpc", "nmpc"]
ENVIRONMENTS = {"static": STATIC, "moving": MOVING, "intercept": INTERCEPT}
REMOTE = "gdrive:rl/gail_airl"
# the sensor-only version: same worlds and seeds, but the controller only gets lidar + odometry.
# VFH and follow-the-gap already use nothing else, so their datasets above are sensor-only too.
SENSOR_REMOTE = "gdrive:rl/gail_airl_sensor"
SENSOR_EXPERTS = [e for e in EXPERTS if e not in ("vfh", "follow_gap")]


def upload(out, remote=REMOTE):
    """Move every finished file to Drive. Keeps it locally if that is not possible."""
    files = sorted(glob.glob(os.path.join(out, "*.tar")) + glob.glob(os.path.join(out, "*.manifest.csv")))
    if not files:
        return
    if not shutil.which("rclone") or "gdrive:" not in subprocess.run(
            ["rclone", "listremotes"], capture_output=True, text=True).stdout:
        print(f"rclone not set up: {len(files)} files waiting in {out}", flush=True)
        return
    for path in files:
        done = subprocess.run(["rclone", "move", path, remote], capture_output=True, text=True)
        print(f"{'uploaded' if done.returncode == 0 else 'UPLOAD FAILED'}: {os.path.basename(path)}"
              + ("" if done.returncode == 0 else " " + done.stderr.strip()[-300:]), flush=True)


def make_dataset(pool, workers, expert, env, out, target, varied, sensor_only=False):
    name = f"{env}_{expert}" + ("_varied" if varied else "")
    folder = os.path.join(out, name)
    os.makedirs(folder, exist_ok=True)
    manifest = os.path.join(folder, "manifest.csv")
    done = []
    if os.path.exists(manifest):                      # resume
        with open(manifest) as f:
            done = list(csv.DictReader(f))
    total, summary = 0, []
    for scenario, share in ENVIRONMENTS[env].items():
        old = [r for r in done if r["scenario"] == scenario]
        steps = sum(int(r["steps"]) for r in old if r["outcome"] == "success")
        outcomes = collections.Counter(r["outcome"] for r in old)
        seed = max((int(r["seed"]) + 1 for r in old), default=0)
        quota = int(target * share)
        limit = max(30, quota // 40)                  # stop if an expert keeps failing here
        while steps < quota and seed < limit:
            count = max(1, min(limit - seed, max(workers, min(6 * workers, (quota - steps) // 200))))
            if quota < 2000:
                count = min(count, workers)
            jobs = [(expert, scenario, "all", s, folder, None if varied else 60.0, False, sensor_only)
                    for s in range(seed, seed + count)]
            seed += count
            for row in pool.imap_unordered(episode, jobs):
                new = not os.path.exists(manifest)
                with open(manifest, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if new:
                        writer.writeheader()
                    writer.writerow(row)
                outcomes[row["outcome"]] += 1
                if row["outcome"] == "success":
                    steps += row["steps"]
        total += steps
        summary.append(f"{scenario}={steps} {dict(outcomes)}")
    shutil.copy(manifest, os.path.join(out, f"{name}.manifest.csv"))
    with tarfile.open(os.path.join(out, name + ".part"), "w") as tar:
        tar.add(folder, arcname=name)
    os.rename(os.path.join(out, name + ".part"), os.path.join(out, name + ".tar"))
    shutil.rmtree(folder)
    print("\n  ".join([f"== {name}: {total} successful steps"] + summary), flush=True)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experts", nargs="+", default=EXPERTS)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--envs", nargs="+", default=["static", "moving"], choices=list(ENVIRONMENTS),
                        help="intercept = moving obstacles timed to cross the route")
    parser.add_argument("--workers", type=int, help="parallel episodes (default: cores - 2)")
    parser.add_argument("--sensor-only", action="store_true",
                        help="controller sees obstacles only through lidar + odometry; separate folders")
    parser.add_argument("--varied", action="store_true",
                        help="second batch: random arena size and time limit")
    args = parser.parse_args()
    remote = SENSOR_REMOTE if args.sensor_only else REMOTE
    if args.sensor_only:
        if args.out == DEFAULT_OUT:
            args.out = os.path.join(os.path.dirname(DEFAULT_OUT), "datasets_sensor")
        if args.experts == EXPERTS:
            args.experts = SENSOR_EXPERTS
    os.makedirs(args.out, exist_ok=True)
    progress = os.path.join(os.path.dirname(args.out), "progress_sensor.csv" if args.sensor_only else "progress.csv")
    finished = set()
    if os.path.exists(progress):
        with open(progress) as f:
            finished = {line.split(",")[0] for line in f}
    workers = args.workers or max(1, os.cpu_count() - 2)
    began = time.time()
    with Pool(workers) as pool:
        for expert in args.experts:
            for env in args.envs:
                name = f"{env}_{expert}" + ("_varied" if args.varied else "")
                if name in finished:
                    continue
                total = make_dataset(pool, workers, expert, env, args.out, args.target, args.varied, args.sensor_only)
                with open(progress, "a") as f:
                    f.write(f"{name},{total}\n")
                if not args.no_upload:
                    upload(args.out, remote)
                print(f"[{(time.time() - began) / 60:.1f} min]", flush=True)
    if not args.no_upload:
        upload(args.out, remote)
    print("ALL DONE")


if __name__ == "__main__":
    main()
