"""
common/spec.py — THE SHARED CONTRACT
=====================================
This file is the agreement between the environment side (Animesh) and the
learning side (Lu). It holds NO simulation and NO learning code: only
constants, one small description object (VVCSpec) and a few checking helpers.

Who uses it:
  * envs/vvc_der_env.py  builds a VVCSpec and always sends data in these formats.
  * envs/mock_env.py     uses the same VVCSpec, so agents can be tested early.
  * agents/*.py          read the VVCSpec to size their networks
                         (number of heads, head sizes, critic outputs).
  * train.py / evaluate.py / plots/*  use the results-format section at the end.

RULE: change this file only when BOTH of us agree, and log it in CHANGELOG.txt.

Quick self-test (run from the vvc-hybrid folder):
    python -m common.spec
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import os

import numpy as np


# =============================================================================
# 1. TIME AND EPISODES
# =============================================================================
DT_H = 0.5                 # one environment step = 30 minutes (0.5 hours)
EPISODE_LEN = 48           # one episode = one day = 48 steps
STEPS_PER_DAY = 48
STEPS_PER_WEEK = 48 * 7    # 336, used for the day-of-week time feature
N_DAYS_DATA = 576          # load data: 2012-08-01 00:00 to 2014-02-28, 576 full days
                           # row index = day * 48 + step_in_day


# =============================================================================
# 2. REWARD OBJECTIVES (K = 3)
# =============================================================================
# The environment returns, every step:
#   r      : one float, the scalar reward  r = r_vec.sum()
#   r_vec  : np.ndarray of shape (3,), in THIS fixed order
OBJ_NAMES = ("cost", "switch", "volt")
N_OBJ = len(OBJ_NAMES)     # 3
OBJ_COST, OBJ_SWITCH, OBJ_VOLT = 0, 1, 2   # index of each objective in r_vec

V_BAND = 0.05              # voltages inside 1 +/- 0.05 pu are not penalised


# =============================================================================
# 3. REGULATOR TAPS AND CAPACITORS (discrete devices)
# =============================================================================
N_TAPS = 33                # tap positions 0..32 (agent's view)
TAP_NEUTRAL = 16           # position 16 = ratio 1.0
TAP_STEP_PU = 0.00625      # 5/8 % per tap step -> ratio = 1 + (tap - 16) * 0.00625
N_CAP_STATES = 2           # capacitor 0 = off, 1 = on


def tap_to_ratio(tap: int) -> float:
    """Agent tap position (0..32) -> transformer tap ratio (0.9..1.1)."""
    return 1.0 + (int(tap) - TAP_NEUTRAL) * TAP_STEP_PU


# =============================================================================
# 4. DEVICE NAMES OF EACH FEEDER
# =============================================================================
# Names only. Sizes, buses and OpenDSS commands live in envs/devices.py
# (Animesh), keyed by these same names. Names are lowercase, as OpenDSS
# returns them. If a device is added or moved, update BOTH files together.
FEEDER_DEVICES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "13": {
        "reg": ("reg1",),
        "cap": ("cap1", "cap2"),
        "pv":  ("pv675",),
        "ess": ("ess671",),
        "dg":  ("dg680",),
    },
    "123": {
        "reg": ("creg1", "creg2a", "creg3a", "creg3c", "creg4"),
        "cap": ("c83", "c88a", "c90b", "c92c"),
        "pv":  ("pv48", "pv65", "pv108"),
        "ess": ("ess49", "ess76"),
        "dg":  ("dg66",),
    },
}


# =============================================================================
# 5. ACTION FORMAT
# =============================================================================
# An action passed to env.step(action) is ALWAYS a dict with two numpy arrays:
#
#   action = {
#       "disc": np.ndarray, dtype int64,   shape (n_disc,)
#               one whole number per discrete device, in VVCSpec.disc_names order
#               regulator: 0..32      capacitor: 0 (off) or 1 (on)
#       "cont": np.ndarray, dtype float32, shape (cont_dim,)
#               one number in [-1, 1] per continuous set-point,
#               in VVCSpec.cont_names order
#   }
#
# The environment turns each continuous number u into real units:
#
# --- OLD (until 2026-12-07): "off" and "all used" only at u = -1 / +1 exactly ---
#   name "<pv>_p"  : PV active power  -> used fraction f = (u + 1) / 2 of the
#                    solar available now (u = -1: fully curtailed, u = +1: all used)
#   name "<dg>_p"  : diesel power -> P = (u + 1) / 2 * kW_max (u = -1: off)
# --- NEW (2026-12-07, batch 2, Lu's change (c)): dead zone of width DEAD_ZONE
#     at the "off" / "all used" end, so the agent reaches them without pushing
#     tanh to its limit. The mapping stays continuous (no jump):
#   name "<pv>_p"  : PV active power  -> used fraction f = min(1, (u + 1) / (2 - DEAD_ZONE))
#                    of the solar available now
#                    (u = -1: fully curtailed, u >= 0.9: all used)
#   name "<dg>_p"  : diesel power -> P = max(0, (u + 1 - DEAD_ZONE) / (2 - DEAD_ZONE)) * kW_max
#                    (u <= -0.9: off, u = +1: full power)
#   Examples (DEAD_ZONE = 0.1): PV u = 0 -> f = 0.526; u = 0.95 -> f = 1.0
#                               diesel u = -0.95 -> 0 kW; u = 0 -> 0.474 * kW_max
# --- unchanged ---
#   name "<pv>_q"  : PV reactive power -> Q = u * sqrt(kVA^2 - P^2)
#                    (+ = inject kvar, - = absorb kvar)
#   name "<ess>_p" : battery power -> P = u * kW_rated
#                    (+ = discharge, - = charge); the env clips it so SOC stays
#                    inside [soc_min, soc_max]
#
# Agents never deal with kW or kvar: they only output numbers in [-1, 1].
# The env reports the power actually applied in the info dict (section 10).
DISC_KEY = "disc"
CONT_KEY = "cont"
DEAD_ZONE = 0.1            # NEW 2026-12-07: width of the PV "all used" / diesel "off" zone


# =============================================================================
# 6. THE FEEDER DESCRIPTION OBJECT
# =============================================================================
@dataclass(frozen=True)
class VVCSpec:
    """Everything an agent needs to know about a feeder's shapes.

    The environment stores it as  env.vvc_spec  (not env.spec, which
    Gymnasium already uses for something else).
    """
    feeder: str                       # "13" or "123"
    disc_dims: Tuple[int, ...]        # options per discrete device, e.g. (33, 2, 2)
    disc_names: Tuple[str, ...]       # e.g. ("reg1", "cap1", "cap2")
    cont_names: Tuple[str, ...]       # e.g. ("pv675_p", "pv675_q", "ess671_p", "dg680_p")
    obs_names: Tuple[str, ...]        # name of every observation entry, in order
    n_obj: int = N_OBJ                # number of reward objectives (3)
    episode_len: int = EPISODE_LEN    # 48

    def __post_init__(self):
        assert len(self.disc_dims) == len(self.disc_names), "disc_dims and disc_names differ in length"
        assert all(n >= 2 for n in self.disc_dims), "every discrete device needs >= 2 options"
        assert len(set(self.obs_names)) == len(self.obs_names), "duplicate observation names"

    # --- sizes the agents use to build their networks ---
    @property
    def obs_dim(self) -> int:
        # """Length of the observation vector (13-bus: 15, 123-bus: 24)."""   # OLD (until 2026-12-07)
        """Length of the observation vector (13-bus: 20, 123-bus: 35).
        NEW 2026-12-07: was 15 / 24 before the voltages were added (section 7, items 8-9)."""
        return len(self.obs_names)

    @property
    def n_disc(self) -> int:
        """Number of discrete devices = number of categorical heads."""
        return len(self.disc_dims)

    @property
    def cont_dim(self) -> int:
        """Number of continuous set-points = size of the Gaussian head."""
        return len(self.cont_names)


# =============================================================================
# 7. OBSERVATION LAYOUT
# =============================================================================
# The observation is ONE flat np.ndarray, dtype float32, shape (obs_dim,),
# always in this order (each part already scaled by the environment):
#
#   1. substation P, phases a, b, c   / (baseKVA / 3)
#   2. substation Q, phases a, b, c   / (baseKVA / 3)
#   3. previous tap of each regulator, scaled to [-1, 1]: (tap - 16) / 16
#   4. previous status of each capacitor: 0 or 1
#   5. SOC of each battery: 0..1
#   6. available solar of each PV, per unit of its rating: 0..1
#   7. cos and sin of the time of day, then cos and sin of the day of week
#   --- NEW (2026-12-07, batch 2, Lu's change (b)): voltages of the PREVIOUS
#       step's power flow (the agent sees the same local voltages as OpenDSS's
#       own controllers, plus the network's lowest and highest voltage).
#       Added at the END, so the indexes of items 1-7 do not change.
#       Each value scaled as (v - 1) / V_BAND:  1.00 pu -> 0,  0.95 -> -1,  1.05 -> +1
#   8. network v_min and v_max (all nodes of the voltage terms)
#   9. voltage at each controller's sensor node: first every regulator, then
#      every capacitor, in spec order. Sensor node = the bus and phase (PTphase)
#      the RegControl / CapControl measures, found from OpenDSS by the env.
#      13-bus : reg1 -> rg60.1, cap1 -> 692.1, cap2 -> 684.3
#      123-bus: creg1 150r.1, creg2a 9r.1, creg3a 25r.1, creg3c 25r.3, creg4 160r.1,
#               c83 82.1, c88a 87.1, c90b 89.2, c92c 91.3
#      Raw bus voltage, no line-drop compensation. A failed power flow keeps the
#      last values; at reset they come from the 00:00 power flow (fallback 1.0 pu).
TIME_FEATURE_NAMES = ("cos_day", "sin_day", "cos_week", "sin_week")
VOLT_FEATURE_NAMES = ("v_min_prev", "v_max_prev")          # NEW 2026-12-07: item 8


def build_obs_names(reg, cap, ess, pv) -> Tuple[str, ...]:
    """Observation names in the fixed order above, for the given device names.
    Example (13-bus, 20 names): p_sub_a, p_sub_b, p_sub_c, q_sub_a, q_sub_b, q_sub_c,
        tap_reg1, cap_cap1, cap_cap2, soc_ess671, solar_pv675,
        cos_day, sin_day, cos_week, sin_week,
        v_min_prev, v_max_prev, v_reg_reg1, v_cap_cap1, v_cap_cap2"""
    names = ["p_sub_a", "p_sub_b", "p_sub_c", "q_sub_a", "q_sub_b", "q_sub_c"]
    names += [f"tap_{r}" for r in reg]
    names += [f"cap_{c}" for c in cap]
    names += [f"soc_{e}" for e in ess]
    names += [f"solar_{p}" for p in pv]
    names += list(TIME_FEATURE_NAMES)
    names += list(VOLT_FEATURE_NAMES)                       # NEW 2026-12-07: item 8
    names += [f"v_reg_{r}" for r in reg]                    # NEW 2026-12-07: item 9, regulators
    names += [f"v_cap_{c}" for c in cap]                    # NEW 2026-12-07: item 9, capacitors
    return tuple(names)


def time_features(global_step: int) -> np.ndarray:
    """cos/sin of time of day and day of week for a step index of the data
    (global_step = day * 48 + step_in_day). Both envs must use this function."""
    day_phase = 2 * np.pi * (global_step % STEPS_PER_DAY) / STEPS_PER_DAY
    week_phase = 2 * np.pi * (global_step % STEPS_PER_WEEK) / STEPS_PER_WEEK
    return np.array([np.cos(day_phase), np.sin(day_phase),
                     np.cos(week_phase), np.sin(week_phase)], dtype=np.float32)


def build_cont_names(pv, ess, dg) -> Tuple[str, ...]:
    """Continuous set-point names in the fixed order: every PV (p, q),
    then every battery (p), then every diesel unit (p)."""
    names = []
    for p in pv:
        names += [f"{p}_p", f"{p}_q"]
    names += [f"{e}_p" for e in ess]
    names += [f"{d}_p" for d in dg]
    return tuple(names)


def split_cont_name(name: str) -> Tuple[str, str, str]:
    """'pv675_q' -> ('pv', 'pv675', 'q').  Returns (kind, device, quantity),
    with kind one of 'pv', 'ess', 'dg'."""
    device, quantity = name.rsplit("_", 1)
    for kind in ("pv", "ess", "dg"):
        if device.startswith(kind):
            return kind, device, quantity
    raise ValueError(f"unknown continuous set-point name: {name}")


# =============================================================================
# 8. BUILDING THE SPEC OF A FEEDER
# =============================================================================
def make_spec(feeder: str) -> VVCSpec:
    """The VVCSpec of feeder "13" or "123", built from FEEDER_DEVICES."""
    dev = FEEDER_DEVICES[str(feeder)]
    return VVCSpec(
        feeder=str(feeder),
        disc_dims=(N_TAPS,) * len(dev["reg"]) + (N_CAP_STATES,) * len(dev["cap"]),
        disc_names=dev["reg"] + dev["cap"],
        cont_names=build_cont_names(dev["pv"], dev["ess"], dev["dg"]),
        obs_names=build_obs_names(dev["reg"], dev["cap"], dev["ess"], dev["pv"]),
    )


# SPEC_13 = make_spec("13")      # obs 15, disc (33, 2, 2), cont 4          # OLD (until 2026-12-07)
# SPEC_123 = make_spec("123")    # obs 24, disc (33,)*5 + (2,)*4, cont 9    # OLD (until 2026-12-07)
SPEC_13 = make_spec("13")      # NEW 2026-12-07: obs 20 (15 + 2 + 3 sensors), disc (33, 2, 2), cont 4
SPEC_123 = make_spec("123")    # NEW 2026-12-07: obs 35 (24 + 2 + 9 sensors), disc (33,)*5 + (2,)*4, cont 9


# =============================================================================
# 9. ACTION HELPERS (used by tests, the mock env and the rule-based policy)
# =============================================================================
def make_action(disc, cont) -> dict:
    """Pack two lists/arrays into a correctly typed action dict."""
    return {DISC_KEY: np.asarray(disc, dtype=np.int64),
            CONT_KEY: np.asarray(cont, dtype=np.float32)}


def random_action(spec: VVCSpec, rng: np.random.Generator) -> dict:
    """A uniformly random valid action. rng = np.random.default_rng(seed)."""
    disc = [rng.integers(n) for n in spec.disc_dims]
    cont = rng.uniform(-1.0, 1.0, size=spec.cont_dim)
    return make_action(disc, cont)


def check_action(spec: VVCSpec, action: dict) -> None:
    """Raise an error if an action does not follow section 5."""
    assert isinstance(action, dict) and set(action) == {DISC_KEY, CONT_KEY}, \
        "action must be a dict with exactly the keys 'disc' and 'cont'"
    d, c = np.asarray(action[DISC_KEY]), np.asarray(action[CONT_KEY])
    assert d.shape == (spec.n_disc,), f"disc shape {d.shape}, expected ({spec.n_disc},)"
    assert c.shape == (spec.cont_dim,), f"cont shape {c.shape}, expected ({spec.cont_dim},)"
    assert np.issubdtype(d.dtype, np.integer), "disc must hold whole numbers"
    assert np.all(d >= 0) and np.all(d < np.array(spec.disc_dims)), "disc value out of range"
    assert np.all(np.isfinite(c)) and np.all(np.abs(c) <= 1.0 + 1e-6), "cont must be in [-1, 1]"


def check_obs(spec: VVCSpec, obs: np.ndarray) -> None:
    """Raise an error if an observation does not follow section 7."""
    assert isinstance(obs, np.ndarray) and obs.dtype == np.float32, "obs must be float32 numpy"
    assert obs.shape == (spec.obs_dim,), f"obs shape {obs.shape}, expected ({spec.obs_dim},)"
    assert np.all(np.isfinite(obs)), "obs contains NaN or inf"


# =============================================================================
# 10. STEP RETURN AND THE INFO DICT
# =============================================================================
# env.reset(seed=None, options=None) -> (obs, info)
#     options={"day": d} starts the episode on data day d (used for testing);
#     otherwise a random training day is chosen.
#
# env.step(action) -> (obs, r, terminated, truncated, info)
#     truncated  = True after step 48 (end of the day). The feeder does not
#                  really stop, so agents SHOULD bootstrap from the last state.
#     terminated = True only if the power flow failed to converge. Agents must
#                  NOT bootstrap (the next state has no value).
#
# info is a dict with EVERY key below, at every step:
INFO_KEYS = (
    "r_vec",       # np.ndarray (3,): scaled reward parts, order OBJ_NAMES; r == r_vec.sum()
    "cost_usd",    # float: real money of this step (grid + diesel + curtailment + degradation), unscaled
    "price",       # float: grid price of this step, $/kWh
    "p_sub_kw",    # float: total substation active power (3 phases), kW
    "q_sub_kvar",  # float: total substation reactive power, kvar
    "loss_kw",     # float: network loss, kW
    "p_pv_kw",     # np.ndarray (n_pv,): PV power actually injected, kW
    "p_curt_kw",   # np.ndarray (n_pv,): curtailed solar = available - used, kW
    "p_ess_kw",    # np.ndarray (n_ess,): battery power applied (+ discharge, - charge), kW
    "soc",         # np.ndarray (n_ess,): battery SOC after this step, 0..1
    "p_dg_kw",     # np.ndarray (n_dg,): diesel power, kW
    "taps",        # np.ndarray (n_reg,): tap positions applied, 0..32
    "caps",        # np.ndarray (n_cap,): capacitor states applied, 0/1
    "n_switch",    # int: sum |change of tap| + sum |change of capacitor| this step
    "v_min",       # float: lowest node voltage, pu
    "v_max",       # float: highest node voltage, pu
    "n_viol",      # int: number of nodes outside 1 +/- 0.05 pu
    "viol_mag",    # float: sum over nodes of max(0, |V - 1| - 0.05), pu
    "converged",   # bool: did the power flow converge
    "day",         # int: data day of this episode (0..575)
    "t",           # int: step within the day (0..47)
)


def check_info(info: dict) -> None:
    """Raise an error if an info dict is missing any key of INFO_KEYS."""
    missing = [k for k in INFO_KEYS if k not in info]
    assert not missing, f"info is missing keys: {missing}"
    assert np.shape(info["r_vec"]) == (N_OBJ,), "r_vec must have shape (3,)"


# =============================================================================
# 11. RESULTS FORMAT (so train.py, evaluate.py and the plots fit together)
# =============================================================================
# Every run writes to   results/<feeder>/<method>/seed<k>/
#   config.json        the full config used by this run
#   train_log.csv      one row per training episode (TRAIN_LOG_COLUMNS)
#   eval_log.csv       one row per evaluation during training (EVAL_LOG_COLUMNS)
#   model.pt           saved agent (not for the rule-based policy)
#   test_steps.csv     written by evaluate.py: one row per test step (INFO_KEYS + method, seed)
#   test_summary.json  written by evaluate.py: metrics averaged over test days
#   val_steps.csv, val_summary.json, val.log   same, by evaluate.py --split val (validation days)
#
# Method names: rule, dqn, ppo_multi, ppo_single, ppo_noscale,
#               sac_multi, sac_single, sac_noscale
#   + suffix "_loss" for the loss-only ablation, "_w3-<value>" for the weight sweep
TRAIN_LOG_COLUMNS = ("env_step", "episode", "day", "return", "cost_usd",
                     "n_switch", "n_viol", "viol_mag")
EVAL_LOG_COLUMNS = ("env_step", "test_cost_per_day", "test_viol_freq",
                    "test_viol_mag", "test_switch_per_day")


def run_dir(results_root: str, feeder: str, method: str, seed: int) -> str:
    """Folder of one run, e.g. results/13/sac_multi/seed0."""
    return os.path.join(results_root, str(feeder), method, f"seed{seed}")


# =============================================================================
# SELF-TEST:  python -m common.spec
# =============================================================================
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for spec in (SPEC_13, SPEC_123):
        print(f"--- feeder {spec.feeder} ---")
        print("obs_dim  :", spec.obs_dim)
        print("disc_dims:", spec.disc_dims, spec.disc_names)
        print("cont     :", spec.cont_dim, spec.cont_names)
        a = random_action(spec, rng)
        check_action(spec, a)
        check_obs(spec, np.zeros(spec.obs_dim, dtype=np.float32))
        print("random action OK:", a)
    print("time features at step 12 (06:00):", time_features(12))
    print("spec.py self-test passed")
