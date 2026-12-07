#!/usr/bin/env bash
# Final 13-bus experiments (2026-12-05): main comparison 5 seeds, ablations 3 seeds, 300k steps (base.yaml).
# One train.py process per (method, seed), at most $PAR at once, longest (SAC) first.
# Usage: nohup bash run_final_13.sh > logs/final_13_queue.out 2>&1 &
set -u
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
PAR=${PAR:-8}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2      # shared server: keep each run to ~2 cores

MAIN="sac_multi ppo_multi dqn"
ABL_SAC="sac_single sac_noscale sac_multi_loss sac_multi_w3-0.25 sac_multi_w3-4"
ABL_PPO="ppo_single ppo_noscale ppo_multi_loss ppo_multi_w3-0.25 ppo_multi_w3-4"

python train.py --method rule --feeder 13

{
  for s in 0 1 2 3 4; do echo "sac_multi $s"; done
  for m in $ABL_SAC; do for s in 0 1 2; do echo "$m $s"; done; done
  for m in ppo_multi dqn; do for s in 0 1 2 3 4; do echo "$m $s"; done; done
  for m in $ABL_PPO; do for s in 0 1 2; do echo "$m $s"; done; done
} | awk '{print $1, $2, NR % 4}' | \
  xargs -P "$PAR" -L 1 bash -c 'python train.py --method "$0" --feeder 13 --seeds "$1" --device "cuda:$2" > /dev/null 2>&1; rc=$?; echo "$(date "+%F %T") finished $0 seed $1 (exit $rc)"'
echo "$(date '+%F %T') ALL DONE"
