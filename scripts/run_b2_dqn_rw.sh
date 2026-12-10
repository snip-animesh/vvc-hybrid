#!/usr/bin/env bash
# 2026-12-09 (Lu): retrain DQN on the WEIGHTED reward w . r_vec (w = [1, 0.5, 1], as PPO / SAC).
#   Before, DQN trained on the env's unweighted sum(r_vec) (w = [1, 1, 1]). Old runs moved to
#   results/b2_old_dqn_w111/{13,123}/dqn. Feeders 13 and 123, seeds 0 1 2, 300k steps, GPUs 0 1 3
#   (not GPU 2). Then test eval of dqn, tables/figures for both feeders.   "ALL DONE"
# Usage (from the project root): nohup bash scripts/run_b2_dqn_rw.sh > logs/b2/dqn_rw/queue.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
TAG=b2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=logs/$TAG/dqn_rw
mkdir -p "$OUT"
GPUS=(0 1 3)

echo "$(date '+%F %T') start dqn retrain (weighted reward), tag $TAG"
i=0
for F in 13 123; do for s in 0 1 2; do
  d=${GPUS[$((i % 3))]}; i=$((i + 1))
  ( python train.py --method dqn --feeder $F --seeds $s --steps 300000 --tag $TAG --device "cuda:$d" \
        > "$OUT/dqn_f${F}_s$s.out" 2>&1; rc=$?
    echo "$(date '+%F %T') finished dqn feeder $F seed $s on cuda:$d (exit $rc)" ) &
done; done
wait
echo "$(date '+%F %T') TRAINING DONE"

for F in 13 123; do
  python evaluate.py --tag $TAG --feeder $F --jobs 8 --method dqn
  python -m plots.test_figures --feeder $F --results results/$TAG
  python -m plots.train_curves --feeder $F --results results/$TAG
done
python figures/b2/123/fig_cost_violation_log.py test
echo "$(date '+%F %T') ALL DONE"
