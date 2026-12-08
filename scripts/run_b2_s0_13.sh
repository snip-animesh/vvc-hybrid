#!/usr/bin/env bash
# 2026-12-07 (npg0, after npg3 was lost): batch 2 rerun, tag b2, 13-bus, seed 0 only.
#   main:     rule, dqn, ppo_multi, sac_multi
#   ablation: ppo,sac _single / _noscale / _multi_loss
# GPUs 0, 1, 3 only (Lu: do not use GPU 2). PPO 600k steps, SAC / DQN 300k.
# Every run saves model.pt / model_best.pt / logs as train.py does (results/b2/13, logs/b2/13).
# After all training: test + val eval, tables/figures -> figures/b2/13.   "ALL DONE"
# Usage (from the project root): nohup bash scripts/run_b2_s0_13.sh > logs/b2/13/queue_s0.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
TAG=b2
GPUS=(0 1 3)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=logs/$TAG/13/stdout
mkdir -p "$OUT"

steps_of() { case $1 in ppo*) echo 600000;; *) echo 300000;; esac; }
METHODS=(sac_multi sac_single sac_noscale sac_multi_loss
         ppo_multi ppo_single ppo_noscale ppo_multi_loss dqn)

echo "$(date '+%F %T') start, tag $TAG, seed 0, GPUs ${GPUS[*]}"
python train.py --method rule --feeder 13 --tag $TAG > "$OUT/rule.out" 2>&1; rc=$?
echo "$(date '+%F %T') rule done (exit $rc)"

i=0
for m in "${METHODS[@]}"; do
  d=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
  ( python train.py --method "$m" --feeder 13 --seeds 0 --steps "$(steps_of "$m")" \
        --tag $TAG --device "cuda:$d" > "$OUT/${m}_s0.out" 2>&1; rc=$?
    echo "$(date '+%F %T') finished $m seed 0 on cuda:$d (exit $rc)" ) &
done
wait
echo "$(date '+%F %T') TRAINING DONE"

ALL=(rule "${METHODS[@]}")
python evaluate.py --tag $TAG --feeder 13 --jobs 8 --method "${ALL[@]}"
python evaluate.py --tag $TAG --feeder 13 --jobs 8 --split val --method "${ALL[@]}"
python -m plots.test_figures --feeder 13 --results results/$TAG
python -m plots.train_curves --feeder 13 --results results/$TAG
echo "$(date '+%F %T') ALL DONE"
