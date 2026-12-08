#!/usr/bin/env bash
# 2026-12-07 (npg0): group 4 of experiment_plan.md, term-scale invariance, tag b2, 13-bus, seed 0 only.
#   {sac,ppo}_{multi,single,noscale}_tsv-{4,0.25} -> 12 runs (f = 1 is the group-1 run in results/b2/13)
# GPUs 0, 1, 3 only (Lu: do not use GPU 2). PPO 600k steps, SAC 300k.
# Prints the sigma-floor check first (floor kept at 0.01, Lu 2026-12-07), then trains, then test + val eval
# of the new runs and tables/figures of all of results/b2 -> figures/b2/13.
# Usage (from the project root): nohup bash scripts/run_b2_tsv_s0_13.sh > logs/b2/13/queue_tsv_s0.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
TAG=b2
GPUS=(0 1 3)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=logs/$TAG/13/stdout
mkdir -p "$OUT"

echo "$(date '+%F %T') sigma-floor check (b2 f=1 runs, last 30k env steps; floor = 0.01 x max_j sigma_j)"
python - <<'PY'
import glob
import numpy as np
import pandas as pd
for method, prefix in (("sac_multi", "sigma_"), ("ppo_multi", "adv_std_")):
    rows = []
    for f in sorted(glob.glob(f"results/b2/13/{method}/seed*/update_log.csv")):
        d = pd.read_csv(f)
        d = d[d["env_step"] > d["env_step"].max() - 30000]
        rows.append([d[f"{prefix}{i}"].mean() for i in range(3)])
    if not rows:
        print(f"  {method}: no update_log.csv"); continue
    s = np.mean(rows, axis=0)
    for f_ in (4.0, 0.25):
        t = s.copy(); t[2] *= f_
        floor = 0.01 * t.max()
        print(f"  {method} f={f_:g}: sigma {np.round(t, 3)}, floor {floor:.3f}, "
              f"volt {'BINDS' if t[2] < floor else 'ok'}, switch {'BINDS' if t[1] < floor else 'ok'}")
PY

steps_of() { case $1 in ppo*) echo 600000;; *) echo 300000;; esac; }
METHODS=()
for a in sac ppo; do for c in multi single noscale; do for f in 4 0.25; do METHODS+=("${a}_${c}_tsv-$f"); done; done; done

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
