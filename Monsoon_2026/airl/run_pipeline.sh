#!/bin/bash
# Full pipeline, one stage at a time (laptop-friendly). Stages whose outputs already exist are skipped,
# so the script can simply be started again after an interruption.
#
#   Start (detached, resource-limited: 2 CPU threads, 1.5 GB RAM, lowest priority):
#     systemd-run --user --unit=airl-pipeline --collect -p MemoryMax=1500M -p MemorySwapMax=0 \
#         -p CPUQuota=200% -p Nice=19 -p WorkingDirectory=$PWD bash run_pipeline.sh
#   Progress:   tail -f logs/pipeline.log        Stop:  systemctl --user stop airl-pipeline
#
# Or run it directly in a terminal:  bash run_pipeline.sh
set -u
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
PY="${PY:-$DIR/../gail_env/bin/python}"
STEPS="${STEPS:-500000}"
EVAL_EPISODES="${EVAL_EPISODES:-30}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs results/airl results/gail results/bc results/comparison
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/pipeline.log; }

stage() {   # stage <name> <output-that-marks-it-done> <command...>
  local name="$1" done_file="$2"; shift 2
  if [ -e "$done_file" ]; then log "skip $name ($done_file exists)"; return 0; fi
  log "start $name: $*"
  if "$@" > "logs/$name.log" 2>&1; then log "done  $name"; else log "FAILED $name (see logs/$name.log)"; exit 1; fi
}

stage collect demo_dataset.npz        "$PY" collect_dataset.py --episodes 600 --procs 2
stage bc      bc/bc_policy.zip        "$PY" bc/train_imitation.py --epochs 60
stage airl    airl/airl_ppo_model.zip "$PY" airl/airl_ppo_train.py --total-steps "$STEPS"
stage gail    gail/gail_ppo_model.zip "$PY" gail/gail_ppo_train.py --total-steps "$STEPS"
stage evaluate results/comparison/eval.json "$PY" evaluate.py --episodes "$EVAL_EPISODES" --procs 2
stage reward  results/comparison/reward_comparison.md "$PY" reward_analysis.py --episodes 15
stage plots   results/comparison/training_curves.png  "$PY" plots.py
stage demo_airl results/airl/airl_trajectory_original.png "$PY" airl/airl_main.py --no-gui
stage demo_gail results/gail/gail_trajectory_original.png "$PY" gail/main.py --no-gui
stage demo_bc   results/bc/bc_trajectory_original.png     "$PY" bc/bc_main.py --no-gui
log "ALL DONE"
