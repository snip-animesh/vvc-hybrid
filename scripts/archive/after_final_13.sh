#!/usr/bin/env bash
# Waits for run_final_13.sh to finish, then tests every 13-bus run on all test days and draws the figures.
# Usage: nohup bash after_final_13.sh > logs/final_13_after.out 2>&1 &
set -u
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

until grep -q 'ALL DONE' logs/final_13_queue.out 2>/dev/null; do sleep 120; done
echo "$(date '+%F %T') training queue done, failed runs:"
grep -v 'exit 0' logs/final_13_queue.out | grep 'finished .* seed' || echo "  none"

python evaluate.py --all --feeder 13 --jobs 8
python -m plots.test_figures --feeder 13
python -m plots.train_curves --feeder 13
echo "$(date '+%F %T') EVAL AND PLOTS DONE"
