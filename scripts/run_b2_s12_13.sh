#!/usr/bin/env bash
# 2026-12-07 (npg0): groups 1-4 of experiment_plan.md, seeds 1 and 2 (seed 0 already done), tag b2, 13-bus.
#   group 1/2: sac,ppo _multi/_single/_noscale/_multi_loss, dqn                     (9)
#   group 3:   {ppo,sac}_{multi,single}_w3-{0.25,0.5,2,4}                           (16)
#   group 4:   {sac,ppo}_{multi,single,noscale}_tsv-{4,0.25}                        (12)
#   -> 37 configs x 2 seeds = 74 runs; rule needs no seeds.
# GPUs 0, 1, 3 only (Lu: do not use GPU 2). PPO 600k steps, SAC / DQN 300k.
# Pool of PAR runs at a time (16 CPUs), longest (SAC) first.
# After all training: test + val eval of every method (all seeds 0-2), tables/figures -> figures/b2/13(_val).
# Usage (from the project root): nohup bash scripts/run_b2_s12_13.sh > logs/b2/13/queue_s12.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
TAG=b2
PAR=${PAR:-16}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=logs/$TAG/13/stdout
mkdir -p "$OUT"

SAC=(sac_multi sac_single sac_noscale sac_multi_loss)
PPO=(ppo_multi ppo_single ppo_noscale ppo_multi_loss)
for b in sac_multi sac_single; do for v in 0.25 0.5 2 4; do SAC+=("${b}_w3-$v"); done; done
for b in ppo_multi ppo_single; do for v in 0.25 0.5 2 4; do PPO+=("${b}_w3-$v"); done; done
for c in multi single noscale; do for f in 4 0.25; do SAC+=("sac_${c}_tsv-$f"); PPO+=("ppo_${c}_tsv-$f"); done; done
METHODS=("${SAC[@]}" "${PPO[@]}" dqn)

echo "$(date '+%F %T') start, tag $TAG, seeds 1 2, PAR $PAR, GPUs 0 1 3, ${#METHODS[@]} configs"
GPUS=(0 1 3)
i=0
for m in "${METHODS[@]}"; do for s in 1 2; do
  case $m in ppo*) st=600000;; *) st=300000;; esac
  echo "$m $s $st ${GPUS[$((i % 3))]}"; i=$((i + 1))
done; done | xargs -P "$PAR" -L 1 bash -c \
  'python train.py --method "$0" --feeder 13 --seeds "$1" --steps "$2" --tag '"$TAG"' --device "cuda:$3" \
       > '"$OUT"'/"$0"_s"$1".out 2>&1; rc=$?; echo "$(date "+%F %T") finished $0 seed $1 on cuda:$3 (exit $rc)"'
echo "$(date '+%F %T') TRAINING DONE"

ALL=(rule "${METHODS[@]}")
python evaluate.py --tag $TAG --feeder 13 --jobs 8 --method "${ALL[@]}"
python evaluate.py --tag $TAG --feeder 13 --jobs 8 --split val --method "${ALL[@]}"
python -m plots.test_figures --feeder 13 --results results/$TAG
python -m plots.test_figures --feeder 13 --results results/$TAG --split val
python -m plots.train_curves --feeder 13 --results results/$TAG
echo "$(date '+%F %T') ALL DONE"
