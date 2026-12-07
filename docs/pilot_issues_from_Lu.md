**Subject:** Pilot runs done: 4 things in the env/config to fix before the final experiments

Hi Animesh,

I did a first round of pilot training runs to check speed and how many steps we need. The training and test code is ready (train.py, evaluate.py, plots). The pilot also showed some problems on the environment/config side. I didn't change any of your files. Everything is below, with the evidence and why it matters, and everything is also logged in CHANGELOG.txt (entries dated 2026-12-01, "to discuss with Animesh").

**Short version: we should fix items 1–3 before starting the final runs. If we change the env or the costs afterwards, every run (~10–15 GPU-hours for 13-bus alone) has to be redone.**

---

### What I ran

Pilot runs under `results/pilot/` (tag "pilot", kept apart from the final results), with `configs/base.yaml` as it is now, tested on all 173 test days:

| 13-bus | cost $/day | steps with voltage violation | switches/day |
|---|---|---|---|
| rule | 7875 | 30.3% | 29.2 |
| dqn (300k steps) | 8343 | 34.8% | 13.4 |
| ppo_multi (300k steps) | 8392 | 15.6% | 3.0 |
| sac_multi | still running, I'll send it when done | | |

On 123-bus I ran rule plus a short sac_multi (20k steps), mainly to measure speed (~49 ms/step).

---

### 1. Switching count at the first step of each day (affects BOTH feeders), highest priority

**What happens.** In `envs/vvc_der_env.py`, `reset()` puts every day back to tap 16 (neutral) with all capacitors ON. `step()` counts `n_switch = |new taps − previous taps| + |cap changes|`. So the first step of every day counts the jump from this artificial start state as real switching operations. Each of them is charged `c_sw` = $37.5 in `r_vec[1]`.

**Evidence.** In every pilot run and on every test day, `n_switch` at t = 0 equals exactly `|tap − 16|` plus the number of capacitors switched off.
- rule: 6.6 of its 29.2 switches/day come from this jump (tap 16 → ~22.5 every morning). Starting from the previous day's last state, it would be about 1.7.
- ppo_multi: all 3.0 of its switches/day happen at t = 0 (16 → 19). After that it never moves the tap.
- dqn: learned to keep tap 16 at t = 0 and move the tap later in the day to avoid the charge.

**Why it matters.** The switching metric (one of our 3 objectives) and the switching reward include an artefact. Its size differs per method, and the agents learn to game it. The method comparison and the multi-critic results on the switching objective would not be valid. The $/day cost is not affected, because `cost_usd` does not include switching.

**What I'd suggest.** At `reset()`, after loading the first half-hour, solve once with the built-in controllers (`Controlmode=STATIC`) and use the resulting taps/caps as the start state. It is the same for every method and closer to real operation, and only changes made during the day get counted.
A simpler alternative: don't count `n_switch` at t = 0. The downside is that every method then gets a free re-positioning each morning.

---

### 2. Freeze `configs/base.yaml` (cost and price values)

**What happens.** The file still says the prices, `c_dg`, `c_curt`, `c_deg`, `c_sw`, `c_v`, `c_loss` and the battery values are ASSUMED.

**Why it matters.** These numbers decide the trade-off between money and voltage. In the pilot, PPO halves the violations of the rule policy but costs ~$500/day more, and the untrained random policy at step 0 is the cheapest of all (with 89% violations). If the values change, these conclusions can flip and all runs have to be repeated.

**What I need.** Sourced values (with references for the paper), then we freeze the file together.

---

### 3. A validation split

**What happens.** We only have train (days 0–402) and test (days 403–575). During training, train.py evaluates on 30 test days.

**Why it matters.** The number of training steps, `reward_scale` and the weights all get chosen by looking at those curves. That means we'd be tuning on the test set, and the final test numbers would be optimistic. 

**What I need.** A split `"val"` in `envs/vvc_der_env.py` and `envs/mock_env.py`, plus `env.data.val_frac` in `base.yaml`. For example, the last ~15% of the training days, or every k-th training day so all seasons are covered. Test days stay as they are. Once it's in, I'll switch train.py's evaluation to `"val"` (a one-line change on my side). The test set is then used only once, by evaluate.py.

---

### 4. 123-bus: almost always over-voltage, and the regulators hunt

**What happens (rule policy, 173 test days).**
- 89.1% of steps have a voltage violation, on average 63 nodes outside 1 ± 0.05 pu. The 13-bus has 30.3% and 6 nodes.
- Almost all of it is over-voltage: v_max > 1.05 in 7398 of 8304 steps, median v_max 1.082 pu, 95th percentile 1.131 pu. The power flow always converges.
- 144 switches/day. Even without the t = 0 effect from item 1, that's still 2.6 switches per half-hour (sac_multi: 5.3).
- The 5th regulator sits at tap ~27.9 at t = 0, about a +7.4% boost, while the feeder is over-voltage most of the time.

**Why it matters.** If even the rule policy violates 89% of the time, the voltage metric can't separate the methods, so the 123-bus results would not be usable.

**What to check.** The RegControl settings (vreg, band, PT ratio), especially for the 5th regulator; the source voltage; PV size and location; the voltage bases (e.g. the 0.48 kV bus 610 behind the transformer); and which nodes go into the violation count.
This is lower priority than 1–3: I can start the 13-bus experiments without it.

---

### What happens next

1. You fix 1–3 (and 4 when possible) and log it in CHANGELOG.
2. I switch training evaluation to the val split, then rerun a short pilot with the final config to choose the number of training steps (currently 100k; the pilot suggests ~200–250k for PPO).
3. Then the final 13-bus runs: 5 seeds for the main comparison, 3 for ablations. That's about 8–12 hours on the 4 GPUs.
4. 123-bus once item 4 is understood.

Let me know if anything is unclear. I can share the pilot tables or plots.

Thanks,
Lu
