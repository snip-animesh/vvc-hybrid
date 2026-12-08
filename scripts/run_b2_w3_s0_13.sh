#!/usr/bin/env bash
# 2026-12-07 (npg0): group 3 of experiment_plan.md, voltage-weight sensitivity, tag b2, 13-bus, seed 0 only.
#   {ppo,sac}_{multi,single}_w3-{0.25,0.5,2,4}  -> 16 runs (w3 = 1 is the group-1/2 run in results/b2/13)
# GPUs 0, 1, 3 only (Lu: do not use GPU 2). PPO 600k steps, SAC 300k.
# After all training: test + val eval of the new runs, then tables/figures of all of results/b2 -> figures/b2/13.
# Usage (from the project root): nohup bash scripts/run_b2_w3_s0_13.sh > logs/b2/13/queue_w3_s0.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
TAG=b2
GPUS=(0 1 3)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=logs/$TAG/13/stdout
mkdir -p "$OUT"

steps_of() { case $1 in ppo*) echo 600000;; *) echo 300000;; esac; }
METHODS=()
for base in sac_multi sac_single ppo_multi ppo_single; do
  for v in 0.25 0.5 2 4; do METHODS+=("${base}_w3-$v"); done
done

echo "$(date '+%F %T') start, tag $TAG, seed 0, GPUs ${GPUS[*]}, ${#METHODS[@]} runs"
i=0
for m in "${METHODS[@]}"; do
  d=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
  ( python train.py --method "$m" --feeder 13 --seeds 0 --steps "$(steps_of "$m")" \
        --tag $TAG --device "cuda:$d" > "$OUT/${m}_s0.out" 2>&1; rc=$?
    echo "$(date '+%F %T') finished $m seed 0 on cuda:$d (exit $rc)" ) &
done
wait
echo "$(date '+%F %T') TRAINING DONE"

python evaluate.py --tag $TAG --feeder 13 --jobs 8 --method "${METHODS[@]}"
python evaluate.py --tag $TAG --feeder 13 --jobs 8 --split val --method "${METHODS[@]}"
python -m plots.test_figures --feeder 13 --results results/$TAG
python -m plots.test_figures --feeder 13 --results results/$TAG --split val
python -m plots.train_curves --feeder 13 --results results/$TAG
echo "$(date '+%F %T') ALL DONE"
