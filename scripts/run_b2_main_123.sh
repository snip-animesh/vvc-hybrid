#!/usr/bin/env bash
# 2026-12-08 (npg0): group 1 (main comparison) on the 123-bus feeder AS IS (Lu: no env fix yet,
#   just to see the results; reg4 is still the ganged 3-phase regulator, loads at 1x mean).
#   rule, dqn, ppo_multi, sac_multi; seeds 0 1 2; tag b2 -> results/b2/123, logs/b2/123, figures/b2/123.
# GPUs 0, 1, 3 only (Lu: do not use GPU 2). PPO 600k steps, SAC / DQN 300k.
# After all training: test eval, tables/figures.   "ALL DONE"
# Usage (from the project root): nohup bash scripts/run_b2_main_123.sh > logs/b2/123/queue_main.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
TAG=b2
F=123
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=logs/$TAG/$F/stdout
mkdir -p "$OUT"
METHODS=(sac_multi ppo_multi dqn)
GPUS=(0 1 3)

echo "$(date '+%F %T') start, tag $TAG, feeder $F, seeds 0 1 2, GPUs ${GPUS[*]}"
python train.py --method rule --feeder $F --tag $TAG > "$OUT/rule.out" 2>&1; rc=$?
echo "$(date '+%F %T') rule done (exit $rc)"

i=0
for m in "${METHODS[@]}"; do for s in 0 1 2; do
  case $m in ppo*) st=600000;; *) st=300000;; esac
  d=${GPUS[$((i % 3))]}; i=$((i + 1))
  ( python train.py --method "$m" --feeder $F --seeds $s --steps $st --tag $TAG --device "cuda:$d" \
        > "$OUT/${m}_s$s.out" 2>&1; rc=$?
    echo "$(date '+%F %T') finished $m seed $s on cuda:$d (exit $rc)" ) &
done; done
wait
echo "$(date '+%F %T') TRAINING DONE"

ALL=(rule "${METHODS[@]}")
python evaluate.py --tag $TAG --feeder $F --jobs 8 --method "${ALL[@]}"
python -m plots.test_figures --feeder $F --results results/$TAG
python -m plots.train_curves --feeder $F --results results/$TAG
echo "$(date '+%F %T') ALL DONE"
