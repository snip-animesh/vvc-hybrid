# Experiment plan (13-bus)

*Lu, last updated 2026-12-08 (results of groups 1–4, 3 seeds, added under each group). Replaces `next_experiments.md` (renamed). Everything here runs on one code
version (commit 3ab2637 on npg0) and one config, so all groups can be compared with each other.
The 123-bus feeder is left out until its over-voltage issue (91 % violations under the rule policy) is fixed.*

Five experiment groups:

| Group | Question | Variable | Methods |
|---|---|---|---|
| 1. Main comparison | Do the hybrid-action multi-critic agents beat the rule policy and DQN? | the control method | `rule`, `dqn`, `ppo_multi`, `sac_multi` |
| 2. Ablation | Which parts of the multi-critic design matter? | critic type, per-term scaling, reward definition | `{ppo,sac}_single`, `{ppo,sac}_noscale`, `{ppo,sac}_multi_loss` |
| 3. Voltage-weight sensitivity | Does multi follow a change of the voltage weight more smoothly than single? | voltage weight w3 | `{ppo,sac}_{multi,single}_w3-<v>` |
| 4. Term-scale invariance | Is multi unaffected by the unit of a reward term, while single and noscale are not? | factor f on the voltage term | `{ppo,sac}_{multi,single,noscale}_tsv-<f>` |
| 5. σ freeze (only if time allows) | Does the drift of σ during training change the result? | σ updated all the time vs frozen after a warm-up | `{ppo,sac}_multi_fz` |

---

## Common setup (all groups)

**Environment.**
- IEEE 13-bus feeder in OpenDSS, with time steps of 30 min and 48 steps per day.
- Day split:
  - train: 335 days
  - val: 68 days (every 6th of days 0–402)
  - test: 173 days (days 403–575)
- Reward vector r = (cost, switching, voltage), in $ divided by `reward_scale` 100:
  - cost: grid energy at the time-of-use price, plus diesel, curtailed PV and battery throughput
  - switching: `c_sw` = $37.5 per tap or capacitor step
  - voltage: `c_v` = $187.5 per pu outside 1 ± 0.05, summed over the nodes
- Observation (20 values):
  - substation P and Q, taps, capacitors, battery SOC, solar, time
  - v_min and v_max of the previous step
  - the voltages at the three controller sensor nodes `rg60.1`, `692.1`, `684.3` (PT phase, raw voltage)
- Action dead zone 0.1: PV is fully used when u ≥ 0.9 and the diesel is off when u ≤ −0.9.

**Fixed parameters** (`configs/base.yaml`, frozen; do not change between groups):

| | Value |
|---|---|
| weights w (cost, switching, voltage) | [1, 0.5, 1] |
| γ | 0.99 |
| battery | c_deg $0.05/kWh, η_c = η_d = 0.95, SOC 0.1–0.9, start 0.5 |
| diesel / curtailment | $0.25/kWh / $0.05/kWh |
| grid price | 0.08 (0–7 h, 23–24 h), 0.30 (16–21 h), 0.15 otherwise, $/kWh; export earns nothing |
| PPO | 256×2, lr 3e-4, rollout 2048, 10 epochs, minibatch 256, clip 0.2, GAE λ 0.95, ent 0.01, vf 0.5, grad norm 0.5, adv floor 0.01 |
| SAC | 256×2, lr 3e-4, buffer 1e5, batch 256, τ 0.005, warm-up 2000, 1 update/step, discrete target entropy 0.5·Σ log n_k, σ EMA 0.99, σ floor 0.01 |
| DQN | 120×2, lr 5e-4, 7 levels per set-point, buffer 1e5, batch 64, target copy 500, ε 1 → 0.02 over 20k |

**Training length:** PPO 600k env steps; SAC and DQN 300k.

**Checkpoint:** evaluated every 10k steps on 30 val days. `model_best.pt` is the checkpoint with the lowest
`val_score` = w0·cost + w1·c_sw·switches + w2·c_v·viol_mag ($/day). It uses the run's own w, so a `_w3`
run is scored with its own w3. A `_tsv` run is scored in physical units with the base w.

**Evaluation:** `evaluate.py` on the 173 test days (once, for the paper) and on the 68 val days (diagnosis).
Reported: `figures/<tag>/13/summary_table.txt`:
- Return ($/day) = −(cost + c_sw·switches + c_v·viol_mag), every method scored with the base prices
- cost $/day
- violation steps %
- violation magnitude
- switches/day
- R_w

**Seeds:** 3 seeds (0, 1, 2) for every trained configuration of groups 1–4, tag `b2`. Seed 0 ran on 2026-12-07
(`scripts/run_b2_s0_13.sh`, `run_b2_w3_s0_13.sh`, `run_b2_tsv_s0_13.sh`), seeds 1–2 on 2026-12-07/08
(`scripts/run_b2_s12_13.sh`, 74 runs, all exit 0, done 2026-12-08 10:21). `rule` has no seed.

**Results files** (all tables: mean ± std over seeds, test split unless stated):
- test: `figures/b2/13/summary_table.txt` (all methods), `table_main.txt`, `table_critic_ablation.txt`,
  `table_loss_ablation.txt`, `daily_metrics.csv` (per method, seed and day)
- val: the same files in `figures/b2/13_val/`

**Saved per run:** `results/<tag>/13/<method>/seed<k>/` holds:
- `config.json`
- `model.pt` (end of training) and `model_best.pt`
- `eval_log.csv`
- `update_log.csv` (losses, entropy, σ)
- `train.log`

After `evaluate.py` it also holds `test_*` and `val_*`. Logs are in `logs/<tag>/13/`.

---

## 1. Main comparison

**Question.** Do agents that control the hybrid action (taps and capacitors discrete; PV, battery, diesel and
PV reactive power continuous) give a better trade-off than the standard rule controllers and DQN?

**Variable.** The control method. Everything else is fixed.

**Methods.**

| Method | What it is |
|---|---|
| `rule` | OpenDSS's own regulator and capacitor controllers. PV fully used at unity power factor, diesel off, battery on a fixed timetable (charge at full power 00–06 h, discharge 16–21 h, idle otherwise). No training, evaluated once. |
| `dqn` | Multi-head DQN (one head per device), continuous set-points discretised to 7 levels. |
| `ppo_multi` | Hybrid PPO, one critic head per reward term, each term's advantage scaled by its own std σᵢ (Xu et al. 2023). |
| `sac_multi` | Hybrid SAC, one Q head per reward term plus an entropy head. The actor maximises Σ wᵢ Q⁽ⁱ⁾ / σᵢ, with σᵢ = EMA of the std of Q⁽ⁱ⁾ (our extension of Xu 2023 to SAC). |

**Expected result.**
- The RL methods have fewer voltage violations than `rule` and a higher Return.
- The weak point to watch is cost. In the γ = 0.95 batch, the RL cost gap came mostly from using the diesel
  as voltage support, and PPO skipped battery arbitrage.
- Batch 2 changed γ to 0.99 (night charging can pay off at the evening peak), added the voltage observations
  and added the dead zone. All three are meant to close that gap.
- `ppo_multi` is expected to be at least as good as `rule` on R_w.
- `sac_multi` may switch almost never late in training. This is the σ feedback, see group 5.

**Status.** Done, 3 seeds (2026-12-08).

**Results** (test, 173 days; `figures/b2/13/table_main.txt`):

| Method | Return ($/day) | Cost ($/day) | Switching (ops/day) | Violation steps (%) | Violation (pu/day) | Seeds |
|---|---|---|---|---|---|---|
| `rule` | −8931 | 7875 | 22.5 | 30.2 | 1.123 | – |
| `dqn` | −8948 ± 77 | 8164 ± 67 | 14.1 ± 3.2 | 41.4 ± 2.6 | 1.364 ± 0.191 | 3 |
| `ppo_multi` | **−8750 ± 18** | 8457 ± 62 | 5.7 ± 1.3 | 21.3 ± 2.5 | 0.422 ± 0.036 | 3 |
| `sac_multi` | −8903 ± 84 | 8640 ± 143 | 4.9 ± 1.8 | 20.0 ± 2.0 | 0.422 ± 0.052 | 3 |

Val (68 days): Return `rule` −7727, `dqn` −7830 ± 86, `ppo_multi` −7705 ± 55, `sac_multi` −7828 ± 76.

Against the expected result:
- Violations: both multi agents ~20–21 % of steps vs 30 % for `rule`, magnitude about ⅓ of `rule`'s.
  Switching 5–6 ops/day vs 22.5.
- Return: `ppo_multi` above `rule` by ~$180/day on test (about equal on val); `sac_multi` about equal to `rule`.
- Cost is still the weak point: +$580/day (`ppo_multi`) and +$765/day (`sac_multi`) vs `rule`.
- `dqn` is worse than `rule` on Return and violations.
- `sac_multi` does not stop switching late in training (val switching ~3/day at 300k, not 0).

Figures:
- Cost + switching vs violation, iso-Return lines (all base methods, also group 2):
  ![](figures/b2/13/fig_cost_violation.png)
- Parts of each method's Return: ![](figures/b2/13/fig_return_breakdown.png)
- Training and val curves (3 seeds, band = ±1 std, dot = `model_best.pt` step):
  ![](figures/b2/13/fig_learning_curves.png)
- Per-day difference to `rule`: ![](figures/b2/13/fig_daily_diff.png)
- One test day, seed 0: ![](figures/b2/13/fig_example_day.png)

---

## 2. Ablation

**Question.** Which part of the design causes the result of group 1?

**Variable.** One design element at a time, compared with `*_multi`:

| Method | Changed element | Compared with `*_multi` it tests |
|---|---|---|
| `{ppo,sac}_single` | One critic on the weighted reward r_w = Σ wᵢ rᵢ, no per-term scaling | the value of separate critics plus per-term scaling |
| `{ppo,sac}_noscale` | Three critics, but σᵢ = 1 (no per-term scaling) | the value of the scaling alone |
| `{ppo,sac}_multi_loss` | The first reward term is network loss (c_loss·losses, $0.15/kWh) instead of the money cost. The agent never sees prices. | that a cost-aware reward is needed for low cost (the usual loss-minimising VVC formulation) |

Same steps, parameters and evaluation as group 1.

**Expected result.**
- `_multi_loss`: cost clearly higher, because it ignores prices, diesel and battery cost. Voltage about the same.
- `_noscale` vs `_multi`: without scaling, the term with the largest returns (cost) dominates the gradient.
  Expected: more violations or more switching than `_multi`.
- `_single` vs `_multi`: with fixed w the two have the same objective. The difference should show in learning
  speed and stability, and more clearly in groups 3 and 4.
- In the γ = 0.95 batch, `ppo_single` and `ppo_noscale` were slightly better than `ppo_multi` on R_w. If that
  holds in batch 2, the argument for multi rests on groups 3 and 4 (controllability and unit invariance),
  not on group 1.

**Status.** Done, 3 seeds (2026-12-08).

**Results** (test; `figures/b2/13/table_critic_ablation.txt`, `table_loss_ablation.txt`):

| Method | Return ($/day) | Cost ($/day) | Loss (kWh/day) | Switching (ops/day) | Violation steps (%) | Violation (pu/day) |
|---|---|---|---|---|---|---|
| `ppo_multi` | −8750 ± 18 | 8457 ± 62 | 950 ± 190 | 5.7 ± 1.3 | 21.3 ± 2.5 | 0.422 ± 0.036 |
| `ppo_single` | **−8512 ± 65** | 8266 ± 48 | 850 ± 59 | 3.4 ± 0.6 | 26.0 ± 5.3 | 0.630 ± 0.129 |
| `ppo_noscale` | −8727 ± 91 | 8323 ± 63 | 810 ± 12 | 7.4 ± 2.2 | 30.9 ± 4.9 | 0.665 ± 0.098 |
| `ppo_multi_loss` | −9131 ± 74 | 8929 ± 37 | 709 ± 21 | 2.7 ± 0.7 | 27.3 ± 5.8 | 0.536 ± 0.154 |
| `sac_multi` | **−8903 ± 84** | 8640 ± 143 | 755 ± 20 | 4.9 ± 1.8 | 20.0 ± 2.0 | 0.422 ± 0.052 |
| `sac_single` | −9766 ± 280 | 8386 ± 111 | 849 ± 13 | 28.7 ± 3.3 | 37.9 ± 1.7 | 1.626 ± 0.257 |
| `sac_noscale` | −9578 ± 82 | 8447 ± 21 | 779 ± 19 | 24.8 ± 3.3 | 35.3 ± 3.9 | 1.071 ± 0.161 |
| `sac_multi_loss` | −9040 ± 15 | 8932 ± 7 | 721 ± 17 | 0.3 ± 0.2 | 28.7 ± 1.7 | 0.513 ± 0.049 |

Against the expected result:
- `_multi_loss`: as expected, cost ~$290–470/day higher and the lowest network loss. Unlike the
  expectation, violations are also higher (27–29 % vs 20–21 %).
- `_noscale` vs `_multi`: as expected, more violations for both (PPO +9.6 points, SAC +15.3) and more
  switching (PPO 7.4 vs 5.7, SAC 24.8 vs 4.9).
- `_single` vs `_multi`:
  - SAC: multi is clearly better on every metric except cost.
  - PPO: the γ = 0.95 pattern holds, `ppo_single` has the best Return (−8512 vs −8750, lower cost) but more
    violations (26.0 vs 21.3 %). So for PPO the argument for multi rests on groups 3 and 4.

Figures:
- Cost + switching vs violation: ![](figures/b2/13/fig_cost_violation.png) (same figure as group 1)
- Training and val curves of the ablation variants:
  ![](figures/b2/13/fig_ablation_curves_ppo.png)
  ![](figures/b2/13/fig_ablation_curves_sac.png)

---

## 3. Voltage-weight sensitivity

**Question.** When the voltage weight w3 is changed, does multi move along the cost–violation trade-off
smoothly and predictably, and does single do the same?

**Variable.** w3 ∈ {0.25, 0.5, 1, 2, 4}; w1 = 1 and w2 = 0.5 stay fixed. w3 = 1 is the group-1/2 run. Suffix
`_w3-<v>`, read by the agent (`method_options`). Checkpoint selection uses the run's own w.

**Methods.** `ppo_multi`, `ppo_single`, `sac_multi`, `sac_single`, each with `_w3-0.25`, `_w3-0.5`, `_w3-2`
and `_w3-4` → 16 new configurations. Same steps and parameters as group 1.
- Seeds: 3 (0, 1, 2).

**Expected result.**
- Higher w3 gives fewer violations and more cost and switching, for every method.
- multi: a monotone and smooth trade-off curve. Because of the per-term scaling, w3 acts as a relative
  importance.
- single: the response may be jumpy or saturate, because the voltage term's share of the weighted return
  changes with its magnitude, not only with w3.
- Earlier observation (γ = 0.95): `sac_multi_w3-4` switched 23.5 times/day, more than `rule`. With w3 = 4 the
  switching σ grows and the effective switching weight falls to about 4×.

**Status.** Done, 3 seeds (2026-12-08).

**Results** (test; rows of `figures/b2/13/summary_table.txt`; w3 = 1 is the group-1/2 run):

| Method | | w3 = 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| `ppo_multi` | Violation steps (%) | 30.0 ± 1.7 | 23.5 ± 2.2 | 21.3 ± 2.5 | 21.2 ± 3.9 | 17.6 ± 2.0 |
| | Violation (pu/day) | 0.742 | 0.510 | 0.422 | 0.469 | 0.356 |
| | Cost ($/day) | 8305 | 8454 | 8457 | 8468 | 8623 |
| | Switching (ops/day) | 3.4 | 4.3 | 5.7 | 8.3 | 7.5 |
| `ppo_single` | Violation steps (%) | 47.0 ± 19.7 | 47.8 ± 16.5 | 26.0 ± 5.3 | 23.2 ± 5.0 | 23.4 ± 6.2 |
| | Violation (pu/day) | 1.631 | 0.866 | 0.630 | 0.523 | 0.466 |
| | Cost ($/day) | 8215 | 8359 | 8266 | 8439 | 8513 |
| | Switching (ops/day) | 5.9 | 3.9 | 3.4 | 4.7 | 4.1 |
| `sac_multi` | Violation steps (%) | 28.4 ± 2.7 | 21.8 ± 1.2 | 20.0 ± 2.0 | 25.2 ± 3.8 | 19.4 ± 0.8 |
| | Violation (pu/day) | 0.623 | 0.475 | 0.422 | 0.468 | 0.383 |
| | Cost ($/day) | 8481 | 8568 | 8640 | 8711 | 8697 |
| | Switching (ops/day) | 1.4 | 6.1 | 4.9 | 10.7 ± 7.0 | 30.9 ± 3.2 |
| `sac_single` | Violation steps (%) | 57.8 ± 1.9 | 46.7 ± 4.3 | 37.9 ± 1.7 | 31.3 ± 2.3 | 29.8 ± 6.6 |
| | Violation (pu/day) | 7.050 | 2.524 | 1.626 | 0.967 | 0.744 |
| | Cost ($/day) | 8273 | 8380 | 8386 | 8390 | 8428 |
| | Switching (ops/day) | 31.7 | 27.0 | 28.7 | 26.0 | 26.8 |

Against the expected result:
- `ppo_multi`: as expected, violations fall almost monotonically with w3 (30.0 → 17.6 %) and cost rises
  (8305 → 8623). Switching rises up to w3 = 2.
- `ppo_single`: as expected for single, a jump between w3 = 0.5 and 1 (48 → 26 %), and below 1 the seeds
  disagree (std ±17–20 points). Above w3 = 1 the curve saturates (~23 %).
- `sac_multi`: not smooth. Violations are non-monotone (w3 = 2 worse than 1). At w3 ≥ 2 switching grows
  strongly (10.7, then 30.9/day, above `rule`'s 22.5). This is the effect expected from the switching σ at
  w3 = 4 (see the earlier observation above), now on 3 seeds.
- `sac_single`: monotone in violations, but at a high level (30–58 %) and with ~27–32 switches/day at every w3.

Figure (cost and switching vs violation magnitude, log x, w3 labels at the ends; mean ± seed std):
![](figures/b2/13/fig_tradeoff.png)
- Open: the figure is hard to read (labels overlap near x ≈ 0.4–0.5; `sac_single` w3 = 0.25 at x ≈ 7 stretches
  the axis). Layout to be fixed.

---

## 4. Term-scale invariance

**Question.** The main claim of the multi method is that the weights express relative importance
independently of the units of each term. Rescaling one reward term (e.g. a different $ price per pu of
voltage violation) should leave multi unchanged, but act like a weight change for single and noscale.

**Variable.** A factor f on the voltage term, f ∈ {0.25, 1, 4}:
- The env multiplies r_vec[2] by f, the non-convergence penalty included, so it is a pure rescaling.
- Physical outputs (cost $, switches, viol_mag) are unchanged.
- f = 1 is the group-1/2 run.
- Suffix `_tsv-<f>`, read by the env (`term_scale = [1, 1, f]`).
- f = 4 / 0.25 matches w3 = 4 / 0.25 of group 3, so the two can be put side by side.

**Methods.** `ppo_multi`, `ppo_single`, `ppo_noscale`, `sac_multi`, `sac_single`, `sac_noscale`, each with
`_tsv-0.25` and `_tsv-4` → 12 new configurations. Same steps and parameters as group 1.
- Checkpoint selection in physical units with the base w, so it is not affected by f.
- Seeds: 3 (0, 1, 2), 36 runs.

**Expected result.**

| | multi | single, noscale |
|---|---|---|
| f = 4 | about the same as f = 1 (σ_volt grows by 4 and cancels it) | moves like w3 = 4. For single, f = 4 is exactly the training objective of w3 = 4. |
| f = 0.25 | about the same as f = 1 | moves like w3 = 0.25 |

Measured as |Δ| / seed std per metric, in a cost-vs-violation plot with arrows from f = 1, and next to group 3:
- single: `_tsv-f` ≈ `_w3-f`
- multi: `_tsv-f` ≈ base

**Caveat: the σ floor.**
- σᵢ ≥ 0.01·maxⱼ σⱼ. If 0.25·σ_volt falls below the floor, multi is no longer exactly invariant.
- Checked on the batch-2 seed-0 σ logs (2026-12-07, `figures/b2/13/sigma/sigma_trajectories.txt`,
  0.25·σ_volt of the f = 1 run vs the floor):
  - `ppo_multi`: does not bind (margin ≥ 1.6×, ~2.2× late in training).
  - `sac_multi`: borderline late in training (margin 0.95–1.03× from ~200k steps, binds in 2 of 30 logged
    intervals; at 300k 0.107 vs floor 0.111). σ_cost rises 8.2 → 11.1 while σ_volt falls 0.50 → 0.43.
    When it binds, σ_volt is raised by ≤ ~5 %, so the effective voltage weight is ≤ ~5 % lower.
  - f = 4 is not affected (4·σ_volt stays below σ_cost, so the floor does not change).
- **Decision (Lu, 2026-12-07): keep the floor at 0.01 for group 4 and report this.** The deviation is
  expected to be small compared with the seed std. In the report, state that `sac_multi_tsv-0.25` is
  invariant only up to this ≤ ~5 % effect late in training, and check the σ logs of the actual tsv runs.

**Status.** Done, 3 seeds (2026-12-08). Code checked on the real 13-bus env (2026-12-07): with the same day and
actions, obs and physical info are identical and only r_vec[2] is multiplied by f. Seed 0:
`scripts/run_b2_tsv_s0_13.sh`; seeds 1–2: `scripts/run_b2_s12_13.sh`. (`scripts/run_b2_tsv_13.sh` is the old
npg3 version, not used.)

**σ floor in the actual runs** (seed 0, `update_log.csv`, last 30k steps): the floor never binds.
`sac_multi_tsv-0.25` σ_volt 0.138 vs floor 0.111 (0 % of updates below it); `ppo_multi_tsv-0.25` 0.162 vs 0.067.
The pre-run estimate (0.109 vs 0.111, from 0.25 × σ_volt of the f = 1 run) was pessimistic: σ_volt does not
scale exactly with f. So the change of `sac_multi` at f = 0.25 below is not caused by the floor.

**Results** (test; rows of `figures/b2/13/summary_table.txt`; f = 1 is the group-1/2 run):

| Method | f | Return ($/day) | Cost ($/day) | Switching (ops/day) | Violation steps (%) | Violation (pu/day) |
|---|---|---|---|---|---|---|
| `ppo_multi` | 0.25 | −8719 ± 90 | 8427 ± 42 | 5.2 ± 1.8 | 24.0 ± 6.3 | 0.506 ± 0.108 |
| | 1 | −8750 ± 18 | 8457 ± 62 | 5.7 ± 1.3 | 21.3 ± 2.5 | 0.422 ± 0.036 |
| | 4 | −8793 ± 39 | 8454 ± 29 | 6.7 ± 0.6 | 22.2 ± 5.6 | 0.470 ± 0.119 |
| `ppo_single` | 0.25 | −8668 ± 198 | 8266 ± 122 | 4.9 ± 1.5 | 46.7 ± 19.9 | 1.160 ± 0.335 |
| | 1 | −8512 ± 65 | 8266 ± 48 | 3.4 ± 0.6 | 26.0 ± 5.3 | 0.630 ± 0.129 |
| | 4 | −8723 ± 103 | 8503 ± 47 | 3.4 ± 1.7 | 24.4 ± 5.2 | 0.485 ± 0.128 |
| `ppo_noscale` | 0.25 | −8827 ± 70 | 8381 ± 161 | 5.0 ± 0.9 | 49.9 ± 22.0 | 1.369 ± 0.424 |
| | 1 | −8727 ± 91 | 8323 ± 63 | 7.4 ± 2.2 | 30.9 ± 4.9 | 0.665 ± 0.098 |
| | 4 | −8764 ± 53 | 8409 ± 15 | 7.0 ± 1.7 | 25.4 ± 6.0 | 0.503 ± 0.127 |
| `sac_multi` | 0.25 | −9007 ± 95 | 8615 ± 96 | 7.7 ± 2.8 | 27.5 ± 4.2 | 0.538 ± 0.050 |
| | 1 | −8903 ± 84 | 8640 ± 143 | 4.9 ± 1.8 | 20.0 ± 2.0 | 0.422 ± 0.052 |
| | 4 | −8762 ± 82 | 8530 ± 22 | 4.1 ± 2.1 | 20.1 ± 1.3 | 0.413 ± 0.023 |
| `sac_single` | 0.25 | −10381 ± 94 | 8383 ± 54 | 33.4 ± 0.6 | 55.3 ± 3.1 | 3.980 ± 0.643 |
| | 1 | −9766 ± 280 | 8386 ± 111 | 28.7 ± 3.3 | 37.9 ± 1.7 | 1.626 ± 0.257 |
| | 4 | −9571 ± 132 | 8428 ± 132 | 26.8 ± 3.9 | 29.8 ± 6.6 | 0.744 ± 0.255 |
| `sac_noscale` | 0.25 | −9816 ± 58 | 8319 ± 103 | 22.2 ± 1.2 | 49.6 ± 7.0 | 3.542 ± 0.782 |
| | 1 | −9578 ± 82 | 8447 ± 21 | 24.8 ± 3.3 | 35.3 ± 3.9 | 1.071 ± 0.161 |
| | 4 | −9336 ± 154 | 8399 ± 59 | 21.3 ± 2.0 | 27.9 ± 2.5 | 0.734 ± 0.128 |

|Δ| / seed std against f = 1 (per-seed test means; std = √((s₁² + s_f²)/2); last column = violation steps
of the matching `_w3-f` run of group 3):

| Method | f | Return | Cost | Switching | Viol. steps | Viol. pu | `_tsv-f` viol. % | `_w3-f` viol. % |
|---|---|---|---|---|---|---|---|---|
| `ppo_multi` | 0.25 | 0.4 | 0.5 | 0.2 | 0.5 | 0.9 | 24.0 | 30.0 |
| | 4 | 1.2 | 0.0 | 0.8 | 0.2 | 0.5 | 22.2 | 17.6 |
| `ppo_single` | 0.25 | 0.9 | 0.0 | 1.1 | 1.2 | 1.7 | 46.7 | 47.0 |
| | 4 | 2.0 | 4.1 | 0.0 | 0.3 | 0.9 | 24.4 | 23.4 |
| `ppo_noscale` | 0.25 | 1.0 | 0.4 | 1.2 | 1.0 | 1.9 | 49.9 | – |
| | 4 | 0.4 | 1.5 | 0.2 | 0.8 | 1.2 | 25.4 | – |
| `sac_multi` | 0.25 | 0.9 | 0.2 | 1.0 | 1.9 | 1.8 | 27.5 | 28.4 |
| | 4 | 1.4 | 0.9 | 0.3 | 0.1 | 0.2 | 20.1 | 19.4 |
| `sac_single` | 0.25 | 2.4 | 0.0 | 1.6 | 5.6 | 3.9 | 55.3 | 57.8 |
| | 4 | 0.7 | 0.3 | 0.4 | 1.4 | 2.8 | 29.8 | 29.8 |
| `sac_noscale` | 0.25 | 2.7 | 1.4 | 0.8 | 2.1 | 3.6 | 49.6 | – |
| | 4 | 1.6 | 0.9 | 1.0 | 1.9 | 1.9 | 27.9 | – |

Against the expected result:
- `ppo_multi`: invariant as expected. Every |Δ| ≤ 1.2 seed std. At f = 0.25 it does not follow `_w3-0.25`
  (24.0 vs 30.0 % violations).
- `ppo_single`, `ppo_noscale`: at f = 0.25 violations go up ~20 points (but with ±20 between seeds, so
  |Δ|/std only 1.0–1.2). `ppo_single_tsv-f` ≈ `ppo_single_w3-f`, as expected (same training objective).
- `sac_multi`: f = 4 invariant (all ≤ 1.4). **f = 0.25 not fully invariant**: violations +7.5 points
  (1.9 std), switching 4.9 → 7.7. It lands close to `sac_multi_w3-0.25` (27.5 vs 28.4 %), i.e. it behaves partly
  like a weight change. Not the σ floor (see above).
- `sac_single`, `sac_noscale`: clearly not invariant at f = 0.25 (violations +14–17 points, 2.1–5.6 std),
  and `sac_single_tsv-f` ≈ `sac_single_w3-f`.
- f = 4 lowers violations for single and noscale (as expected, like w3 = 4) and leaves both multi methods
  unchanged.

Figure (2026-12-08; `figures/b2/13/tsv/fig_term_scale.py`, standalone so `plots/test_figures.py` is
unchanged; val version `fig_term_scale_val.png`). Cost and switching vs violation magnitude (log x), rows
PPO / SAC, arrows from f = 1 (large filled) to f = 0.25 (hollow) and f = 4 (small filled); mean over 3 seeds,
thin bars = seed std; `rule` left out (it only stretches the cost axis). Short arrows = invariant.
![](figures/b2/13/tsv/fig_term_scale.png)

---

## 5. σ freeze (only if time allows)

*Lower priority: run this group only if time is left after groups 1–4.*

**Question.** In the multi methods σᵢ keeps adapting during training. In `sac_multi` (γ = 0.95) the effective
switching weight w_sw·σ_cost/σ_sw rose from 5× at 10k steps to 42× at 300k:
- the agent switches less
- so σ_sw shrinks
- so the switching weight grows
- so the agent switches even less

Is this feedback loop what drives late-training behaviour (almost no switching)?

**Variable.** σ dynamic (as now, Xu 2023) vs σ computed normally during a warm-up and then frozen.

Freezing keeps unit independence, because the frozen σ is still measured from the data: a term multiplied by
10 gives a 10× warm-up σ. Only the adaptation after the warm-up is removed.

**Methods.** `sac_multi_fz` and `ppo_multi_fz`, compared with `sac_multi` and `ppo_multi` from group 1. The
suffix can be combined, e.g. `sac_multi_fz_w3-4`. Same steps and parameters as group 1, plus:

| | SAC | PPO |
|---|---|---|
| Warm-up | 30k env steps (chosen on the γ = 0.95 runs: voltage ratio settled at ~26×, switching ratio still ~7×). To be re-checked on the batch-2 `sac_multi` σ trajectory. | To be decided from the batch-2 `ppo_multi` `adv_std_0/1/2` trajectory |
| Frozen value | the EMA σ at the end of the warm-up | to be decided, e.g. the mean per-rollout σ over the warm-up |

Seeds: to be decided. The earlier plan was 3.

**Expected result.**
- With σ frozen, the switching weight stays at its warm-up level, so switching/day should not drift towards 0
  late in training.
- Cost and violations: open question. Two readings:
  - Final results similar: the dynamic σ is harmless. Report the drift as a property and keep Xu 2023's version
    as the main method.
  - Clearly different: report the feedback as a limitation of dynamic σ, and freezing as a simple fix.
- Also compared: the σ and effective-weight trajectories, and switches/day over training.

**Status.** Not implemented. To add:
- `_fz` in the suffix regex (`agents/__init__.py`) and in `method_options` (`agents/networks.py`)
- stop updating σ after the warm-up in `agents/sac_hybrid.py` and `agents/ppo_hybrid.py`
- warm-up length in the `sac` / `ppo` config sections

The prerequisite, PPO σ logging (`adv_std_<i>`, before the floor), is done and active in batch 2.

---

## Order

1. ~~Groups 1–2, seed 0.~~ Done 2026-12-07.
2. ~~From the batch-2 σ logs: the σ-floor check for group 4.~~ Done; floor kept at 0.01, does not bind in the runs.
3. ~~Seed counts (3) and queue groups 3 and 4 plus the extra seeds of groups 1–2.~~ Done 2026-12-08 10:21.
   SAC 300k took ~3 h per run with 16 runs in parallel on npg0 (GPUs 0/1/3).
4. ~~Evaluate on val and test.~~ Done; tables above. Still to do: write them into the report, fix the
   `fig_tradeoff` layout. (Group-4 figure done 2026-12-08.)
5. Only if time allows: group 5 (σ freeze). Set the PPO warm-up and re-check the SAC one from the batch-2
   σ logs, implement `_fz`, then queue and evaluate as above.
