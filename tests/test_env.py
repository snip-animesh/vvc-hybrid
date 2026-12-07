"""
tests/test_env.py — automatic checks of the environment side (Animesh)
=======================================================================
Run from the vvc-hybrid folder:
    python -m pytest tests/test_env.py -v

Each test_... function is one check; pytest runs them all and prints
PASSED / FAILED for each. Expected output (last line):
    ========== 21 passed in ...s ==========      (NEW 2026-12-07: 18 + 3 batch-2 tests)

OpenDSS holds ONE feeder per Python process, so the 13-bus checks run here
directly and the 123-bus checks run in a separate process (last test).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from common.spec import (SPEC_13, EPISODE_LEN, TAP_NEUTRAL, INFO_KEYS,
                         random_action, make_action, check_obs, check_info,
                         V_BAND, DEAD_ZONE)               # NEW 2026-12-07: batch-2 tests
from envs import make_env, make_env_for_method, env_options_for_method
from envs.vvc_der_env import load_config
from envs import profiles, devices
from baselines.rule_based import RuleBasedPolicy

ROOT = Path(__file__).resolve().parents[1]


# -----------------------------------------------------------------------------
# Shared objects (created once for the whole file)
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def env(cfg):
    # """13-bus training env. Example: env.vvc_spec.obs_dim == 15"""   # OLD (until 2026-12-07)
    """13-bus training env. Example: env.vvc_spec.obs_dim == 20 (NEW 2026-12-07: was 15)"""
    return make_env("13", "train", cfg)


def idle_action(spec):
    """Neutral taps, capacitors on, PV all solar at Q = 0, battery idle, diesel off.
    Example (13-bus): {"disc": [16, 1, 1], "cont": [1.0, 0.0, 0.0, -1.0]}"""
    cont = [1.0 if n.startswith("pv") and n.endswith("_p") else (-1.0 if n.startswith("dg") else 0.0)
            for n in spec.cont_names]
    disc = [TAP_NEUTRAL if n == 33 else 1 for n in spec.disc_dims]
    return make_action(disc, cont)


# -----------------------------------------------------------------------------
# 1. Data and settings
# -----------------------------------------------------------------------------
# --- OLD (until 2026-12-02): two splits -------------------------------------
# def test_day_split():
#     """576 days: 403 for training, 173 for testing, no overlap.
#     Example: train = [0 .. 402], test = [403 .. 575]"""
#     train, test = profiles.split_days(0.7)
#     assert len(train) == 403 and len(test) == 173
#     assert train[-1] == 402 and test[0] == 403
#     assert len(set(train) & set(test)) == 0

# --- NEW (2026-12-02, pilot issue 3): three splits ----------------------------
def test_day_split():
    """576 days: 335 train, 68 validation (every 6th of days 0-402), 173 test.
    No overlap, nothing lost, test unchanged.
    Example: val = [0, 6, 12, ..., 402], train = [1..5, 7..11, ...], test = [403..575]"""
    train, val, test = profiles.split_days(0.7, 6)
    assert (len(train), len(val), len(test)) == (335, 68, 173)
    assert val[0] == 0 and val[-1] == 402 and test[0] == 403 and test[-1] == 575
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
    assert len(set(train) | set(val) | set(test)) == 576


def test_val_covers_weekdays_and_months():
    """Validation days fall on all 7 weekdays and in all 12 months.
    Example: day 0 = Wed 2012-08-01, day 6 = Tue, day 12 = Mon, ... day 36 = Thu"""
    import pandas as pd
    _, val, _ = profiles.split_days(0.7, 6)
    dates = pd.Timestamp("2012-08-01") + pd.to_timedelta(val, unit="D")
    assert set(dates.dayofweek) == set(range(7))
    assert set(dates.month) == set(range(1, 13))


def test_val_env_uses_val_days_only(cfg):
    """make_env(..., "val") only ever picks validation days."""
    e = make_env("13", "val", cfg)
    _, val, _ = profiles.split_days(cfg["env"]["data"]["train_frac"], cfg["env"]["data"]["val_every"])
    assert np.array_equal(e.days, val)
    assert {e.reset(seed=s)[1]["day"] for s in range(20)} <= set(val.tolist())
    assert not set(make_env("13", "train", cfg).days) & set(val.tolist())


def test_price_by_step(cfg):
    """48 prices for one day. Example: step 0 (00:00) = 0.08, step 20 (10:00) = 0.15,
    step 34 (17:00) = 0.30, step 47 (23:30) = 0.08"""
    p = profiles.price_by_step(cfg["env"]["price"])
    assert p.shape == (48,)
    assert p[0] == 0.08 and p[20] == 0.15 and p[34] == 0.30 and p[47] == 0.08


def test_profiles_shape_and_range(env):
    """Load multipliers (27649 rows, one column per load) and solar 0..1 per row."""
    assert env.load_mult.shape == (profiles.N_ROWS, len(env.load_names))
    assert np.all(np.isfinite(env.load_mult)) and env.load_mult.min() >= 0
    assert env.solar.shape == (profiles.N_ROWS,)
    assert env.solar.min() >= 0.0 and env.solar.max() <= 1.0
    assert env.solar.max() > 0.3, "solar never above 0.3 per unit: profile looks wrong"


def test_device_names_match_spec():
    """Every name in spec.py has a row in devices.py, and the other way round."""
    from common.spec import FEEDER_DEVICES
    for feeder in ("13", "123"):
        for kind in ("pv", "ess", "dg"):
            assert set(FEEDER_DEVICES[feeder][kind]) == set(devices.DEVICES[feeder][kind])


# -----------------------------------------------------------------------------
# 2. Gymnasium API and the contract
# -----------------------------------------------------------------------------
def test_reset_returns_valid_obs(env):
    # """reset -> (obs, info). Example: obs float32 (15,), info {"day": 118, "t": 0}"""   # OLD
    """reset -> (obs, info). Example: obs float32 (20,), info {"day": 118, "t": 0} (NEW 2026-12-07: was 15)"""
    obs, info = env.reset(seed=0)
    check_obs(SPEC_13, obs)
    assert info["t"] == 0 and info["day"] in env.days


def test_one_day_random_actions(env):
    """48 random steps: valid obs and info every step, r == sum(r_vec),
    SOC inside [0.1, 0.9], the day ends with truncated=True after exactly 48 steps."""
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    for k in range(EPISODE_LEN):
        obs, r, term, trunc, info = env.step(random_action(SPEC_13, rng))
        check_obs(SPEC_13, obs)
        check_info(info)
        assert abs(r - float(info["r_vec"].sum())) < 1e-4
        assert np.all(info["soc"] >= env.soc_min - 1e-6) and np.all(info["soc"] <= env.soc_max + 1e-6)
        assert info["converged"] and not term
        assert trunc == (k == EPISODE_LEN - 1)


def test_same_seed_same_day(cfg):
    """Example: reset(seed=7) gives the same day every time."""
    e1, e2 = make_env("13", "train", cfg), make_env("13", "train", cfg)
    assert e1.reset(seed=7)[1]["day"] == e2.reset(seed=7)[1]["day"]


def test_test_split_days_only(cfg):
    """A test env only ever picks test days (>= 403)."""
    e = make_env("13", "test", cfg)
    days = {e.reset(seed=s)[1]["day"] for s in range(20)}
    assert min(days) >= 403


# -----------------------------------------------------------------------------
# 3. Physics and accounting
# -----------------------------------------------------------------------------
def test_switch_count(env):
    """Example: taps 16 -> 19 and cap1 1 -> 0 in one step = 3 + 1 = 4 operations."""
    a = idle_action(SPEC_13)
    env.reset(options={"day": 100})
    env.step(a)
    moved = a["disc"].copy()
    moved[0], moved[1] = 19, 0
    _, _, _, _, info = env.step(make_action(moved, a["cont"]))
    assert info["n_switch"] == 4
    assert info["taps"][0] == 19 and info["caps"][0] == 0


# --- NEW (2026-12-02, pilot issue 1): the day starts from the controllers' state
def test_start_state_from_controllers(env):
    """reset() starts from the taps/caps OpenDSS's own controllers choose at 00:00,
    and the observation shows them. Keeping them at t = 0 costs NO switching.
    Example (the numbers depend on the day): reset(day 100) -> taps [21], caps [1, 1];
             step with taps [21], caps [1, 1] -> n_switch 0"""
    obs, _ = env.reset(options={"day": 100})
    k = SPEC_13.obs_names.index("tap_reg1")
    assert abs(obs[k] - (env.taps[0] - TAP_NEUTRAL) / TAP_NEUTRAL) < 1e-6
    keep = make_action(list(env.taps) + list(env.caps), idle_action(SPEC_13)["cont"])
    _, _, _, _, info = env.step(keep)
    assert info["n_switch"] == 0


def test_rule_no_fake_switching_at_first_step(cfg):
    """Rule-based policy: almost no switching at t = 0 any more (before the fix it
    was the jump from tap 16 / caps ON, about 7 per day on the 13-bus feeder).
    Example: first-step switches on 5 test days -> [0, 0, 0, 0, 0]"""
    e = make_env_for_method("rule", "13", "test", cfg)
    pol = RuleBasedPolicy(e.vvc_spec, cfg)
    first = []
    for day in e.days[:5]:
        obs, _ = e.reset(options={"day": int(day)})
        _, _, _, _, info = e.step(pol.act(obs))
        first.append(info["n_switch"])
    assert sum(first) <= 1, f"first-step switches {first}"


def test_battery_limits(env):
    """Full discharge from SOC 0.5 for 10 steps stops at 0.1; then full charge stops at 0.9.
    Example: SOC 0.5 -> 0.368 -> 0.237 -> 0.105 -> 0.1 -> 0.1 ..."""
    a = idle_action(SPEC_13)
    k = SPEC_13.cont_names.index("ess671_p")
    env.reset(options={"day": 100})
    cont = a["cont"].copy()
    cont[k] = 1.0
    for _ in range(10):
        _, _, _, _, info = env.step(make_action(a["disc"], cont))
    assert abs(info["soc"][0] - env.soc_min) < 1e-6 and abs(info["p_ess_kw"][0]) < 1.0
    cont[k] = -1.0
    for _ in range(10):
        _, _, _, _, info = env.step(make_action(a["disc"], cont))
    assert abs(info["soc"][0] - env.soc_max) < 1e-6


def test_curtailment_and_diesel(env):
    """PV p = -1 curtails all solar; diesel p = +1 gives its full 400 kW.
    Example (noon, solar 0.6): p_pv_kw [0.0], p_curt_kw [600.0], p_dg_kw [400.0]"""
    a = idle_action(SPEC_13)
    sunny = int(np.argmax(env.solar.reshape(-1)[:403 * 48]))       # sunniest training row
    env.reset(options={"day": sunny // 48})
    for _ in range(sunny % 48):
        env.step(a)
    cont = a["cont"].copy()
    cont[SPEC_13.cont_names.index("pv675_p")] = -1.0
    cont[SPEC_13.cont_names.index("dg680_p")] = 1.0
    _, _, _, _, info = env.step(make_action(a["disc"], cont))
    assert info["p_pv_kw"][0] < 1.0 and info["p_curt_kw"][0] > 100.0
    assert abs(info["p_dg_kw"][0] - devices.DEVICES["13"]["dg"]["dg680"]["kw_max"]) < 1.0


# --- NEW (2026-12-07, batch 2): voltages in the observation and the dead zone ---
def test_obs_has_previous_voltages(env):
    """The last observation entries v_min_prev / v_max_prev are the PREVIOUS power
    flow's lowest / highest voltage, scaled as (v - 1) / 0.05. At reset they come
    from the 00:00 power flow (not the 1.0 pu fallback).
    Example: info v_min 0.962, v_max 1.047 -> obs v_min_prev -0.76, v_max_prev +0.94"""
    i_min, i_max = SPEC_13.obs_names.index("v_min_prev"), SPEC_13.obs_names.index("v_max_prev")
    obs, _ = env.reset(options={"day": 100})
    assert obs[i_max] > obs[i_min] and abs(obs[i_max] - obs[i_min]) > 1e-3     # real power flow, not 1.0 / 1.0
    rng = np.random.default_rng(3)
    for _ in range(5):
        obs, _, _, _, info = env.step(random_action(SPEC_13, rng))
        assert abs(obs[i_min] - (info["v_min"] - 1.0) / V_BAND) < 1e-4
        assert abs(obs[i_max] - (info["v_max"] - 1.0) / V_BAND) < 1e-4


def test_obs_has_sensor_voltages(env):
    """The sensor nodes are the ones OpenDSS's controllers measure; the obs shows
    their voltage, and the regulator's sensor follows the tap.
    Example: sensor_nodes ['rg60.1', '692.1', '684.3'];
             tap 16 -> v_reg_reg1 about 1.00 pu, tap 26 -> about 1.06 pu"""
    import opendssdirect as dss
    assert env.sensor_nodes == ["rg60.1", "692.1", "684.3"]
    names = ["v_reg_reg1", "v_cap_cap1", "v_cap_cap2"]
    idx = [SPEC_13.obs_names.index(n) for n in names]
    a = idle_action(SPEC_13)
    v_reg = {}
    for tap in (16, 26):
        env.reset(options={"day": 100})
        disc = a["disc"].copy()
        disc[0] = tap
        obs, _, _, _, info = env.step(make_action(disc, a["cont"]))
        v_all = np.array(dss.Circuit.AllBusMagPu())
        assert np.allclose(obs[idx], (v_all[env.sensor_idx] - 1.0) / V_BAND, atol=1e-4)
        v_reg[tap] = 1.0 + V_BAND * obs[idx[0]]
    assert v_reg[26] - v_reg[16] > 0.04, f"regulator sensor does not follow the tap: {v_reg}"


def test_action_dead_zone(env):
    """PV u >= 1 - DEAD_ZONE uses all solar; diesel u <= -(1 - DEAD_ZONE) is off;
    u = -1 still curtails everything and u = +1 still gives full diesel.
    Example (DEAD_ZONE 0.1, sunny step): PV u 0.92 -> curtailed 0 kW; diesel u -0.92 -> 0 kW,
             diesel u 0 -> 0.474 * 400 = 189.5 kW"""
    a = idle_action(SPEC_13)
    k_pv, k_dg = SPEC_13.cont_names.index("pv675_p"), SPEC_13.cont_names.index("dg680_p")
    kw_max = devices.DEVICES["13"]["dg"]["dg680"]["kw_max"]
    edge = 1.0 - DEAD_ZONE + 0.02                                    # just inside the dead zone
    sunny = int(np.argmax(env.solar.reshape(-1)[:403 * 48]))
    for pv_u, dg_u, curt_zero, dg_kw in [(edge, -edge, True, 0.0),
                                         (0.0, 0.0, False, (1.0 - DEAD_ZONE) / (2.0 - DEAD_ZONE) * kw_max)]:
        env.reset(options={"day": sunny // 48})
        for _ in range(sunny % 48):
            env.step(a)
        cont = a["cont"].copy()
        cont[k_pv], cont[k_dg] = pv_u, dg_u
        _, _, _, _, info = env.step(make_action(a["disc"], cont))
        assert (info["p_curt_kw"][0] < 1.0) == curt_zero, info["p_curt_kw"]
        assert abs(info["p_dg_kw"][0] - dg_kw) < 1.0, info["p_dg_kw"]


def test_loss_mode(cfg):
    """Loss-only ablation: r_vec[0] = -c_loss * loss * 0.5 / reward_scale,
    while cost_usd still reports the true money."""
    e = make_env_for_method("sac_multi_loss", "13", "train", cfg)
    assert e.reward_mode == "loss"
    e.reset(seed=0)
    _, _, _, _, info = e.step(idle_action(SPEC_13))
    c = cfg["env"]
    expected = -c["cost"]["c_loss"] * info["loss_kw"] * 0.5 / c["reward_scale"]
    assert abs(info["r_vec"][0] - expected) < 1e-4 and info["cost_usd"] > 0


def test_rule_based_day(cfg):
    """Rule-based on one test day: OpenDSS controllers move taps, the battery
    ends the evening peak near SOC 0.1, diesel stays off."""
    assert env_options_for_method("rule")["builtin_control"]
    e = make_env_for_method("rule", "13", "test", cfg)
    pol = RuleBasedPolicy(e.vvc_spec, cfg)
    obs, _ = e.reset(options={"day": 403})
    socs = []
    for t in range(EPISODE_LEN):
        obs, r, term, trunc, info = e.step(pol.act(obs))
        socs.append(info["soc"][0])
        assert info["p_dg_kw"][0] < 1e-6
    assert socs[11] > 0.85 and socs[41] < 0.15      # full after night charging, empty after peak


# -----------------------------------------------------------------------------
# 4. The 123-bus feeder (separate process)
# -----------------------------------------------------------------------------
def test_123_bus_selftest():
    """Runs 'python -m envs.vvc_der_env 123' and checks it ends with 'self-test passed'."""
    out = subprocess.run([sys.executable, "-W", "ignore", "-m", "envs.vvc_der_env", "123"],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "self-test passed" in out.stdout
