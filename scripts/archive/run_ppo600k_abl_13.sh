#!/usr/bin/env bash
# 2026-12-06: after run_ppo600k_13.sh, also retrain the PPO ablations of experiments 3 and 4 with 600k steps
# (ppo_multi_loss, ppo_multi_w3-0.25, ppo_multi_w3-4; 3 seeds), REPLACING their results/13/ folders,
# so they match ppo_multi at 600k. Then re-test them and redraw the 13-bus figures.
# Usage: nohup bash run_ppo600k_abl_13.sh > logs/ppo600k_abl_13_queue.out 2>&1 &
set -u
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
PAR=${PAR:-9}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

until grep -q 'TRAINING DONE' logs/ppo600k_13_queue.out 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') first PPO batch done, starting ablations"

for m in ppo_multi_loss ppo_multi_w3-0.25 ppo_multi_w3-4; do for s in 0 1 2; do echo "$m $s"; done; done | \
  awk '{print $1, $2, NR % 4}' | \
  xargs -P "$PAR" -L 1 bash -c 'python train.py --method "$0" --feeder 13 --seeds "$1" --steps 600000 --device "cuda:$2" > /dev/null 2>&1; rc=$?; echo "$(date "+%F %T") finished $0 seed $1 (exit $rc)"'
echo "$(date '+%F %T') TRAINING DONE"

until grep -q 'ALL DONE' logs/ppo600k_13_queue.out 2>/dev/null; do sleep 30; done   # its evaluation must not overlap
python evaluate.py --method ppo_multi_loss ppo_multi_w3-0.25 ppo_multi_w3-4 --feeder 13 --jobs 8
python -m plots.test_figures --feeder 13
python -m plots.train_curves --feeder 13
echo "$(date '+%F %T') ALL DONE"
