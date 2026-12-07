#!/usr/bin/env bash
# 2026-12-06: batch 2 (code after patches/2026-12-06_obs_voltage_deadzone_gamma.patch), tag b2, 13-bus.
# Phase 1 = main experiments, the same set as results/13 without w3 (Lu: main first, w3 sweep after):
#   rule (done), dqn / ppo_multi / sac_multi 5 seeds; ppo,sac _single / _noscale / _multi_loss 3 seeds.
#   sac_multi s0-2 and sac_single s0-2 were already started at 18:38 by the stopped w3 queue
#   (scripts/archive/run_b2_w3_13_stopped.sh) and are not started again here.
#   -> wait for every b2 training run, test + val eval, tables/figures -> figures/b2/13.   "MAIN DONE"
# Phase 2 = w3 sweep: {ppo,sac}_{multi,single} x w3 {0.25, 4} x seeds 0-2 (w3 = 1 = phase-1 runs).
#   -> test + val eval of those runs, redraw tables/figures.                               "ALL DONE"
# Steps: PPO 600k, SAC / DQN 300k. SAC first in each phase (longest).
# Usage (from the project root): nohup bash scripts/run_b2_13.sh > logs/b2/13/queue.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
PAR=${PAR:-12}
TAG=b2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

steps_of() { case $1 in ppo*) echo 600000;; *) echo 300000;; esac; }
train_queue() {   # stdin: "method seed" lines
  awk '{print $1, $2, NR % 4}' | while read m s d; do echo "$m $s $(steps_of $m) $d"; done | \
  xargs -P "$PAR" -L 1 bash -c 'python train.py --method "$0" --feeder 13 --seeds "$1" --steps "$2" --tag '"$TAG"' --device "cuda:$3" > /dev/null 2>&1; rc=$?; echo "$(date "+%F %T") finished $0 seed $1 (exit $rc)"'
}
wait_b2() { while pgrep -f "python train.py .*--tag $TAG" > /dev/null; do sleep 60; done; }
evaluate() {   # args: methods
  python evaluate.py --tag $TAG --feeder 13 --jobs 8 --method "$@"
  python evaluate.py --tag $TAG --feeder 13 --jobs 8 --split val --method "$@"
  python -m plots.test_figures --feeder 13 --results results/$TAG
  python -m plots.train_curves --feeder 13 --results results/$TAG
}

echo "$(date '+%F %T') phase 1 (main), PAR=$PAR, tag $TAG"
{ for s in 3 4; do echo "sac_multi $s"; done
  for m in sac_noscale sac_multi_loss; do for s in 0 1 2; do echo "$m $s"; done; done
  for s in 0 1 2 3 4; do echo "ppo_multi $s"; done
  for m in ppo_single ppo_noscale ppo_multi_loss; do for s in 0 1 2; do echo "$m $s"; done; done
  for s in 0 1 2 3 4; do echo "dqn $s"; done; } | train_queue
wait_b2
echo "$(date '+%F %T') MAIN TRAINING DONE"
evaluate rule dqn ppo_multi sac_multi ppo_single sac_single ppo_noscale sac_noscale ppo_multi_loss sac_multi_loss
echo "$(date '+%F %T') MAIN DONE"

echo "$(date '+%F %T') phase 2 (w3 sweep)"
W3=()
for a in sac ppo; do for m in ${a}_multi ${a}_single; do for v in 0.25 4; do W3+=("${m}_w3-$v"); done; done; done
for m in "${W3[@]}"; do for s in 0 1 2; do echo "$m $s"; done; done | train_queue
wait_b2
echo "$(date '+%F %T') W3 TRAINING DONE"
evaluate "${W3[@]}"
echo "$(date '+%F %T') ALL DONE"
