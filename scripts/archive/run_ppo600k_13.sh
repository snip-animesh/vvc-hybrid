#!/usr/bin/env bash
# 2026-12-06: PPO 300k had not converged -> retrain ppo_multi (5 seeds), ppo_single, ppo_noscale (3 seeds)
# with 600k steps, REPLACING their results/13/ folders, then re-test them and redraw the 13-bus figures.
# Usage: nohup bash run_ppo600k_13.sh > logs/ppo600k_13_queue.out 2>&1 &
set -u
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
PAR=${PAR:-11}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

{
  for s in 0 1 2 3 4; do echo "ppo_multi $s"; done
  for m in ppo_single ppo_noscale; do for s in 0 1 2; do echo "$m $s"; done; done
} | awk '{print $1, $2, NR % 4}' | \
  xargs -P "$PAR" -L 1 bash -c 'python train.py --method "$0" --feeder 13 --seeds "$1" --steps 600000 --device "cuda:$2" > /dev/null 2>&1; rc=$?; echo "$(date "+%F %T") finished $0 seed $1 (exit $rc)"'
echo "$(date '+%F %T') TRAINING DONE"

python evaluate.py --method ppo_multi ppo_single ppo_noscale --feeder 13 --jobs 8
python -m plots.test_figures --feeder 13
python -m plots.train_curves --feeder 13
echo "$(date '+%F %T') ALL DONE"
