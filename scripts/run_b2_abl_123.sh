#!/usr/bin/env bash
# 2026-12-08 (npg0): group 2 (ablation) on the 123-bus feeder AS IS (no env fix), seed 0 only (Lu).
#   {ppo,sac}_single, {ppo,sac}_noscale, {ppo,sac}_multi_loss  (6 runs); tag b2 -> results/b2/123.
#   Group 1 (rule, dqn, ppo_multi, sac_multi, seeds 0-2) already done by scripts/run_b2_main_123.sh.
# GPUs 0, 1, 3 only (Lu: do not use GPU 2). PPO 600k steps, SAC 300k.
# After all training: test + val eval of every 123 method, tables/figures -> figures/b2/123(_val).   "ALL DONE"
# 2026-12-09: SEEDS env var (default "0"); seeds 1 2 added (Lu):
#   SEEDS="1 2" nohup bash scripts/run_b2_abl_123.sh > logs/b2/123/queue_abl_s12.out 2>&1 &
# Usage (from the project root): nohup bash scripts/run_b2_abl_123.sh > logs/b2/123/queue_abl.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
TAG=b2
F=123
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=logs/$TAG/$F/stdout
mkdir -p "$OUT"
METHODS=(sac_single sac_noscale sac_multi_loss ppo_single ppo_noscale ppo_multi_loss)
GPUS=(0 1 3)
SEEDS=${SEEDS:-0}

echo "$(date '+%F %T') start, tag $TAG, feeder $F, seeds $SEEDS, GPUs ${GPUS[*]}"
i=0
for m in "${METHODS[@]}"; do for s in $SEEDS; do
  case $m in ppo*) st=600000;; *) st=300000;; esac
  d=${GPUS[$((i % 3))]}; i=$((i + 1))
  ( python train.py --method "$m" --feeder $F --seeds $s --steps $st --tag $TAG --device "cuda:$d" \
        > "$OUT/${m}_s$s.out" 2>&1; rc=$?
    echo "$(date '+%F %T') finished $m seed $s on cuda:$d (exit $rc)" ) &
done; done
wait
echo "$(date '+%F %T') TRAINING DONE"

python evaluate.py --tag $TAG --feeder $F --jobs 8 --method "${METHODS[@]}"
# val eval removed (Lu 12-09)                                                          
python -m plots.test_figures --feeder $F --results results/$TAG
# val eval removed (Lu 12-09)                                              
python -m plots.train_curves --feeder $F --results results/$TAG
echo "$(date '+%F %T') ALL DONE"
