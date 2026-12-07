# Next experiments: sigma warm-up freeze and term-scale invariance (13-bus)

*Lu, 2026-12-06. B: code done and patch applied 2026-12-06; queued as batch-2 phase 3 (`scripts/run_b2_tsv_13.sh`, tag b2, after the w3 sweep). A: planned, not started. Runs after the batch-2 patch
(`patches/2026-12-06_obs_voltage_deadzone_gamma.patch`: γ = 0.99, voltage observations, action dead zone),
on the same environment and config as batch 2, so all comparisons are within one code version.*

Two experiments about the per-term scaling (σ) of the multi-critic methods:

| | Question | Role in the paper |
|---|---|---|
| **A. σ warm-up freeze** | Does the dynamic σ feedback (switching weight drifting 5× → 42×) change the results? | Ablation of a design detail. The main method keeps the dynamic σ (Xu 2023). |
| **B. Term-scale invariance** | Does multi stay the same when one reward term is rescaled, while single and noscale shift? | Direct evidence for the method's main claim: weights express relative importance, independent of units. |

---

## Background: what σ is and how it moves now

- **PPO** (`ppo_multi`, Xu et al. 2023, "Composite Motion Learning with Task Control"): each term's advantage A⁽ⁱ⁾ is standardised over the rollout (2048 steps), with σᵢ = std of A⁽ⁱ⁾. It is recomputed every rollout and is **not logged** yet.
- **SAC** (`sac_multi`, our extension, not in Xu 2023): σᵢ = EMA (0.99) of the batch std of E_d[Q⁽ⁱ⁾]. The actor maximises Σ wᵢ E_d[Q⁽ⁱ⁾] / σᵢ. Logged as `sigma_0/1/2` in `update_log.csv`.
- **Floor**: in both, σᵢ ≥ 0.01 × maxⱼ σⱼ.

The effective weight relative to cost is wᵢ × σ_cost / σᵢ. In the final `sac_multi` runs (5 seeds, mean, range in brackets):

| env step | σ_cost / σ_switch | σ_cost / σ_volt |
|---|---|---|
| 10k | 5 | 14 |
| 30k | 7 | 26 |
| 50k | 11 | 29 |
| 100k | 16 | 29 |
| 150k | 36 | 29 |
| 300k (end) | **42** (37–45) | **27** (26–28) |

- **Voltage** settles by about 30k.
- **Switching keeps climbing.** As the policy switches less, σ_switch shrinks, so the switching weight grows and the policy switches even less. This is a feedback loop, and it shows up as the near-zero switching of SAC late in training.
- In `sac_multi_w3-4` it runs the other way. σ_switch grows to 0.94, the switching weight falls to about 4, and the policy switches 23.5 times/day, more than rule.

---

## A. σ warm-up freeze (ablation)

**Design.** σ is computed exactly as now during a warm-up, then frozen for the rest of training. Freezing keeps unit independence, because σ still comes from the data: if a term is multiplied by 10, the warm-up σ is too. What it removes is the adaptation during training, and with it the feedback loop.

| | SAC | PPO |
|---|---|---|
| Warm-up | **30k env steps**, when the voltage ratio has settled (about 26×) and before the switching ratio drifts (about 7×) | **To be decided after logging PPO's σ** (step A0) |
| Frozen value | the EMA σ at 30k | to be decided with the warm-up (e.g. the mean of the per-rollout σ over the warm-up rollouts) |

**Method names:** `sac_multi_fz`, `ppo_multi_fz`. A suffix like `_loss` / `_w3-`, read by the agent. Combinable, e.g. `sac_multi_fz_w3-4`.

**Steps:**
- **A0 (prerequisite, PPO):** log the per-term advantage std (before the floor) in `update_log.csv` as `adv_std_0/1/2` (**done 2026-12-06**, `agents/ppo_hybrid.py`). Run in batch 2, so batch-2 `ppo_multi` already gives the trajectory. Then pick PPO's warm-up the same way as for SAC.
- **A1:** add the `_fz` suffix:
  - `agents/__init__.py`: `_SUFFIX` regex
  - `agents/networks.py`: `method_options()`
  - `agents/sac_hybrid.py`: `_update_sigma` stops updating once `env_steps >= freeze_steps`
  - `agents/ppo_hybrid.py`: same, per rollout

  Warm-up length goes in the agent's config section (e.g. `sac.sigma_freeze_steps: 30000`). `configs/base.yaml` is shared, so log it in CHANGELOG. All other files are Lu's.
- **A2 runs:** `sac_multi_fz` and `ppo_multi_fz`, 3 seeds each, 13-bus. SAC 300k steps, PPO 600k (same as batch 2).

**Compare** with batch-2 `*_multi` (dynamic σ) on val days, then test:
- cost $/day, violation steps %, switching ops/day, R_w
- σ and effective-weight trajectories
- switching per day over training: does the drift to about 0 disappear?

**Reading the result:**
- **Similar final results:** the dynamic σ is harmless. Report the drift as a property and keep Xu 2023's version.
- **Clearly different:** discuss the feedback as a limitation of dynamic σ, and offer freezing as a simple fix.

---

## B. Term-scale invariance

**Design.** Multiply the **voltage term** r_vec[2] by a constant f before the agent sees it, with **f = 4** and **f = 0.25** (Lu, 2026-12-06; first draft had 10 and 0.1). "Multiply" means the whole term as returned by `step()`, the non-convergence penalty included, so it is a pure rescaling. Everything else is unchanged.

**Why 4 and 0.25:**
- They match the w3 sweep (w3 = 4 / 0.25). For single and noscale, f has the same objective as w3 = f, so the expected shift is read directly from the `*_w3-4` / `*_w3-0.25` runs. For multi, `_tsv-4` should stay near the base run, not move like `_w3-4`. One table then shows: a unit change moves single but not multi, while a weight change moves both.
- f = 0.25 keeps SAC's σ_volt above the floor (see caveat), so no floor control runs are needed if this holds late in training.
- 4× is large enough to show: the final `sac_multi_w3-4` already switched 23.5 times/day.
- Note: single `_tsv-f` and `_w3-f` have the same training objective but different checkpoint selection (`val_score` uses the base weights for `_tsv`), so they are separate runs.

**Methods:** `ppo_multi`, `ppo_single`, `ppo_noscale`, `sac_multi`, `sac_single`, `sac_noscale`. 3 seeds each.
→ 6 methods × 2 factors × 3 seeds = **36 runs**.
Unscaled references: the batch-2 runs of the same methods.

**Expected:**

| | multi | single, noscale |
|---|---|---|
| f = 4 | about the same as unscaled (σ_volt × 4 cancels it) | shifts like a w3 increase. Exactly: single with f = 4 has the same objective as single with w3 = 4 |
| f = 0.25 | about the same (floor not expected to bind, see caveat) | shifts like w3 = 0.25 |

**Caveat: the σ floor (σᵢ ≥ 0.01 × maxⱼ σⱼ) would break invariance if f·σ_volt falls below it.**
Early batch-2 values (γ = 0.99, so different from the γ = 0.95 numbers above):

| | σ_cost | σ_volt | floor | σ_volt at f = 0.25 | binds? |
|---|---|---|---|---|---|
| SAC multi (30k steps) | ≈ 9.1 | ≈ 0.47 | ≈ 0.09 | ≈ 0.12 | no |
| PPO multi (70k steps, adv_std) | ≈ 6.3 | ≈ 1.2 | ≈ 0.06 | ≈ 0.30 | no |

- At f = 4, σ_volt ≈ 1.9 (SAC) / 4.8 (PPO) is still below σ_cost, so the max (and the floor) stay the same.
- f = 0.1 would have bound for SAC (≈ 0.047 < 0.09); this was one reason to use 0.25.
- **To check before running B:** the late-training σ of the batch-2 `sac_multi` / `ppo_multi` runs. If σ_volt × 0.25 drops below the floor there, decide then (lower `sigma_floor` for a control run, or report it).

**Method names (proposed):** suffix `_tsv-<f>`, e.g. `sac_multi_tsv-4`, `ppo_single_tsv-0.25`.

**Implementation** (2026-12-06: Lu's files done; Animesh's files in `patches/2026-12-06_term_scale_tsv.patch`, applied 2026-12-06):
- `envs/vvc_der_env.py`: new option `term_scale` (3 factors, default [1, 1, 1]). Multiply `r_vec` by it after it is computed, then `r = r_vec.sum()`. `info["r_vec"]` is the scaled vector the agent learns from. `cost_usd`, `n_switch`, `viol_mag` etc. stay in physical units.
- `envs/__init__.py`: `env_options_for_method` reads `_tsv-<f>` → `term_scale = [1, 1, f]`.
- `envs/mock_env.py`: same option, so mock tests cover it.
- `agents/__init__.py` (Lu): `_SUFFIX` also strips `_tsv-<f>`, so the agent is the plain method.
- `train.py` (Lu): checkpoint selection (`val_score`) is computed in $ from the physical info, so it is **not** affected by the scaling. `check_term_scale()` stops a `_tsv` run if the env does not scale (patch not applied).

**Metrics:** all in physical units, unaffected by f (cost $/day, violation steps %, switching ops/day). For each method and f, compare with the unscaled run:
- invariance score: |Δ| / seed std, per metric
- trade-off plot: cost vs violation, one marker per (method, f), arrows from f = 1
- next to the w3 sweep: for each method, `_tsv-f` vs `_w3-f` vs base (single: `_tsv-f` ≈ `_w3-f`; multi: `_tsv-f` ≈ base)

**Claim it supports:** "With per-term scaling, rescaling a reward term, e.g. a different $ price for voltage violations, leaves the learned policy (almost) unchanged. Without it, the same rescaling acts like a change of weights." If multi does **not** stay put (apart from the floor case), that is important to know before writing the claim.

---

## Order and budget

1. Batch 2, with the A0 logging included.
2. Decide PPO's warm-up (from A0) and the σ-floor question for B.
3. Implement A1 (Lu's files) and B (patch to Animesh). Mock tests and targeted env tests.
4. Runs, under a tag so batch 2 and the fallback (`results/13/`) are not touched (e.g. `--tag fz`, `--tag ts`):

   | | PPO (600k) | SAC (300k) | Total |
   |---|---|---|---|
   | A | 3 | 3 | 6 |
   | B | 18 | 18 | 36 |

   SAC is the slow part: about 155 min per 300k run when 4 run together (pilot).
5. Evaluate on val (diagnosis), then test once. Add tables to the report.

Related, also planned for after batch 2: the single-critic w3 sweep (`*_single_w3-0.25/4`). Together with B, it gives the weight-independent comparison of multi vs single (trade-off curves).
