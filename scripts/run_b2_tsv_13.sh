#!/usr/bin/env bash
# 2026-12-06: batch 2, phase 3 = experiment B (term-scale invariance, next_experiments.md), tag b2, 13-bus.
# Voltage term of r_vec multiplied by f (suffix _tsv-<f>, patches/2026-12-06_term_scale_tsv.patch, applied):
#   {ppo,sac}_{multi,single,noscale}_tsv-{4,0.25} x seeds 0-2 = 36 runs. PPO 600k, SAC 300k steps.
#   References (f = 1): the phase-1 runs of the same methods; the w3 sweep (phase 2) for single / noscale.
# Waits for "ALL DONE" of scripts/run_b2_13.sh, prints the sigma-floor check (late-training sigma of the
# b2 sac_multi / ppo_multi runs), trains SAC first, then test + val eval and tables -> figures/b2/13.
# Usage (from the project root): nohup bash scripts/run_b2_tsv_13.sh > logs/b2/13/queue_tsv.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vvc-rl
PAR=${PAR:-12}
TAG=b2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "$(date '+%F %T') waiting for 'ALL DONE' in logs/b2/13/queue.out (main + w3 sweep)"
until grep -q 'ALL DONE' logs/b2/13/queue.out 2>/dev/null; do sleep 120; done

echo "$(date '+%F %T') sigma-floor check (last 30k env steps, mean over seeds; floor = 0.01 x max_j sigma_j)"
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
echo "$(date '+%F %T') phase 3 (term-scale invariance), PAR=$PAR, tag $TAG"
TSV=()
for a in sac ppo; do for c in multi single noscale; do for f in 4 0.25; do TSV+=("${a}_${c}_tsv-$f"); done; done; done
for m in "${TSV[@]}"; do for s in 0 1 2; do echo "$m $s"; done; done | \
  awk '{print $1, $2, NR % 4}' | while read m s d; do echo "$m $s $(steps_of $m) $d"; done | \
  xargs -P "$PAR" -L 1 bash -c 'python train.py --method "$0" --feeder 13 --seeds "$1" --steps "$2" --tag '"$TAG"' --device "cuda:$3" > /dev/null 2>&1; rc=$?; echo "$(date "+%F %T") finished $0 seed $1 (exit $rc)"'
while pgrep -f "python train.py .*--tag $TAG" > /dev/null; do sleep 60; done
echo "$(date '+%F %T') TSV TRAINING DONE"

python evaluate.py --tag $TAG --feeder 13 --jobs 8 --method "${TSV[@]}"
python evaluate.py --tag $TAG --feeder 13 --jobs 8 --split val --method "${TSV[@]}"
python -m plots.test_figures --feeder 13 --results results/$TAG
python -m plots.train_curves --feeder 13 --results results/$TAG
echo "$(date '+%F %T') TSV ALL DONE"
