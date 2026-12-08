# Experiment plan (13-bus)

*Lu, last updated 2026-12-07. Replaces `next_experiments.md` (renamed). Everything here runs on one code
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

**Seeds:** seed 0 first for groups 1–2 (running since 2026-12-07 15:00, tag `b2`). The number of seeds for the
final tables is still to be decided. The earlier plan was 5 for main methods and 3 for the rest.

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

**Status.** Seed 0 running (`scripts/run_b2_s0_13.sh`, tag `b2`, GPUs 0/1/3). Test and val evaluation and the
tables run automatically at the end.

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

**Status.** Seed 0 running together with group 1.

---

## 3. Voltage-weight sensitivity

**Question.** When the voltage weight w3 is changed, does multi move along the cost–violation trade-off
smoothly and predictably, and does single do the same?

**Variable.** w3 ∈ {0.25, 0.5, 1, 2, 4}; w1 = 1 and w2 = 0.5 stay fixed. w3 = 1 is the group-1/2 run. Suffix
`_w3-<v>`, read by the agent (`method_options`). Checkpoint selection uses the run's own w.

**Methods.** `ppo_multi`, `ppo_single`, `sac_multi`, `sac_single`, each with `_w3-0.25`, `_w3-0.5`, `_w3-2`
and `_w3-4` → 16 new configurations. Same steps and parameters as group 1.
- Seeds: seed 0 first; the number of further seeds is to be decided. The earlier plan was 3.

**Expected result.**
- Higher w3 gives fewer violations and more cost and switching, for every method.
- multi: a monotone and smooth trade-off curve. Because of the per-term scaling, w3 acts as a relative
  importance.
- single: the response may be jumpy or saturate, because the voltage term's share of the weighted return
  changes with its magnitude, not only with w3.
- Earlier observation (γ = 0.95): `sac_multi_w3-4` switched 23.5 times/day, more than `rule`. With w3 = 4 the
  switching σ grows and the effective switching weight falls to about 4×.

**Status.** Seed 0 queued 2026-12-07 (`scripts/run_b2_w3_s0_13.sh`, tag `b2`, GPUs 0/1/3, log
`logs/b2/13/queue_w3_s0.out`). Test and val evaluation and the figures (`fig_tradeoff`) run automatically at the end.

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
- Seeds: to be decided. The earlier plan was 3 (36 runs).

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

**Status.** Code ready and checked on the real 13-bus env (2026-12-07): with the same day and actions, obs and
physical info are identical and only r_vec[2] is multiplied by f. Not queued. The old queue script
`scripts/run_b2_tsv_13.sh` was written for npg3 and needs updating (seeds, GPUs 0/1/3).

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

1. Groups 1–2, seed 0 (running).
2. From the batch-2 σ logs: the σ-floor check for group 4.
3. Decide the seed counts. Queue groups 3 and 4, plus the extra seeds of groups 1–2. GPUs 0/1/3 only.
   SAC 300k is the slowest: ~2 h per run with 10 runs in parallel on npg0.
4. Evaluate on val (diagnosis), then on test once, and write the tables into the report.
5. Only if time allows: group 5 (σ freeze). Set the PPO warm-up and re-check the SAC one from the batch-2
   σ logs, implement `_fz`, then queue and evaluate as above.
