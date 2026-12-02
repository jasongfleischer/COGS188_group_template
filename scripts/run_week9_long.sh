#!/usr/bin/env bash
# Week 9 long training: five independent 1M-step runs (gamma_low), one after another. Stops at the first problem.
# A seed counts as done only if run_complete() says so (checkpoint + curves that reach total_steps + final eval).
# A seed with leftover files that are NOT complete stops the run: move that directory aside yourself, nothing is
# ever overwritten. Usage (Mac Terminal, cogs188, repo root):  caffeinate -i bash scripts/run_week9_long.sh
set -euo pipefail
CONFIG=${1:-configs/week9_dqn_long_gamma_low.yaml}
NAME=$(python -c "import yaml,sys;print(yaml.safe_load(open('$CONFIG'))['name'])")
STEPS=$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['dqn']['total_steps'])")
SEEDS=$(python -c "import yaml;print(*yaml.safe_load(open('$CONFIG'))['seeds'])")
LOG=results/${NAME}_train.log
mkdir -p results
complete() { python -c "import sys;from warehouse_sabotage.rl.week9_eval import run_complete as r;sys.exit(0 if r('$NAME',$1,$STEPS) else 1)"; }
for s in $SEEDS; do
  if complete "$s"; then
    echo "[$(date +%H:%M:%S)] seed $s already complete: skipping" | tee -a "$LOG"
    continue
  fi
  if [ -e "results/$NAME/curves_seed_$s.csv" ] || [ -e "results/$NAME/seed_$s.pt" ]; then
    echo "seed $s has files but is not a complete run; move results/$NAME aside and rerun (nothing was overwritten)" | tee -a "$LOG"
    exit 1
  fi
  echo "[$(date +%H:%M:%S)] start seed $s ($STEPS steps)" | tee -a "$LOG"
  python scripts/train_dqn.py --config "$CONFIG" --seed "$s" 2>&1 | tee -a "$LOG"
  complete "$s" || { echo "seed $s finished without a complete checkpoint and curves" | tee -a "$LOG"; exit 1; }
  echo "[$(date +%H:%M:%S)] done seed $s" | tee -a "$LOG"
done
echo "[$(date +%H:%M:%S)] all seeds complete: results/$NAME" | tee -a "$LOG"
