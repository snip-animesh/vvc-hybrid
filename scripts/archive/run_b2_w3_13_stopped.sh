#!/usr/bin/env bash
# 2026-12-06: batch 2 (code after patches/2026-12-06_obs_voltage_deadzone_gamma.patch), tag b2.
# w3 sweep, multi vs single critic: {ppo,sac}_{multi,single} x w3 {0.25, 1 (base), 4}, seeds 0-2 = 36 runs, + rule (seed 0) as reference.
# PPO 600k steps, SAC 300k (per-algorithm budgets, as in results/13). SAC first (longest), PPO fills the slots.
# Then: test (best-val model), val re-eval (diagnosis), tables and figures -> figures/b2/13.
# Usage (from the project root): nohup bash scripts/run_b2_w3_13.sh > logs/b2/13/queue.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
PAR=${PAR:-12}
TAG=b2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') start, PAR=$PAR, tag $TAG"

{ echo "rule 0 300000"; for a in sac ppo; do for m in ${a}_multi ${a}_single; do for v in "" _w3-0.25 _w3-4; do for s in 0 1 2; do
    steps=300000; [ $a = ppo ] && steps=600000
    echo "$m$v $s $steps"
  done; done; done; done; } | \
  awk '{print $1, $2, $3, NR % 4}' | \
  xargs -P "$PAR" -L 1 bash -c 'python train.py --method "$0" --feeder 13 --seeds "$1" --steps "$2" --tag '"$TAG"' --device "cuda:$3" > /dev/null 2>&1; rc=$?; echo "$(date "+%F %T") finished $0 seed $1 (exit $rc)"'
echo "$(date '+%F %T') TRAINING DONE"

python evaluate.py --tag $TAG --all --feeder 13 --jobs 8
python evaluate.py --tag $TAG --all --feeder 13 --jobs 8 --split val
python -m plots.test_figures --feeder 13 --results results/$TAG
python -m plots.train_curves --feeder 13 --results results/$TAG
echo "$(date '+%F %T') ALL DONE"
