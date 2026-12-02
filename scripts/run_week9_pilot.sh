#!/usr/bin/env bash
# Week 9 pilot: 5 variants x 2 matched seeds x 300k steps, one after another, then the validation comparison.
# Stops at the first failure. A (variant, seed) whose curves file already exists is skipped, never overwritten,
# so an interrupted run can be restarted with the same command.
# Usage (Mac Terminal, cogs188 env, from the repo root):  caffeinate -i bash scripts/run_week9_pilot.sh
set -euo pipefail
CONFIG=configs/week9_dqn_pilot.yaml
LOG=results/week9_pilot_train.log
mkdir -p results
for v in baseline lr_low gamma_low eps_slow no_shaping; do
  for s in 8100 8101; do
    if [ -f "results/week9_dqn_pilot_${v}/curves_seed_${s}.csv" ]; then
      echo "[$(date +%H:%M:%S)] skip ${v} seed ${s}: already trained" | tee -a "$LOG"
      continue
    fi
    echo "[$(date +%H:%M:%S)] start ${v} seed ${s}" | tee -a "$LOG"
    python scripts/train_dqn.py --config "$CONFIG" --variant "$v" --seed "$s" 2>&1 | tee -a "$LOG"
    echo "[$(date +%H:%M:%S)] done  ${v} seed ${s}" | tee -a "$LOG"
  done
done
echo "[$(date +%H:%M:%S)] all 10 runs finished; comparing on validation seeds" | tee -a "$LOG"
python scripts/compare_pilot.py 2>&1 | tee -a "$LOG"
