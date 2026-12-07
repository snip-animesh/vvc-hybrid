"""
envs/mock_env.py — a fake feeder with the SAME interface as the real one (Lu)
==============================================================================
Why: agents can be built and debugged before (and without) OpenDSS. The mock
env follows common/spec.py exactly — same VVCSpec, same action dict, same
observation size, same 5-value step(), same info keys — but its "physics" is a
toy problem whose BEST ACTION IS KNOWN, so we can check that an agent learns.

    from envs import make_env
    env = make_env("13", "train", cfg, mock=True)      # -> MockVVCEnv
    obs, info = env.reset(seed=0)
    obs, r, terminated, truncated, info = env.step(action)

The toy problem (13-bus spec: disc (33, 2, 2), cont 4):
    best taps       : 20 for every regulator
    best capacitors : 1, 0, 1, 0, ... (alternating)
    best continuous : PV p = +1, PV q = 0, diesel p = -1, and
                      battery p = cos_day of the CURRENT observation
                      (so the agent must read the observation, not just memorise)
    Example best action at 06:00 (cos_day = 0):  {"disc": [20, 1, 0], "cont": [1, 0, 0, -1]}

Reward parts (each in about [-1, 0] per step; r = r_vec.sum()):
    r_vec[0] "cost"   = -mean((cont - best_cont)^2)                 -> 0 when cont is right
    r_vec[1] "switch" = -0.02 * (sum |tap change| + sum |cap change|) -> 0 when nothing moves
    r_vec[2] "volt"   = -(share of regulators not at tap 20
                          + share of capacitors not at their best state) / 2
Example (13-bus): the best action every step gives a day return of about -0.1
(only the first step pays for moving the tap from 16 to 20); a random policy
gives about -100 per day.

Self-test (run from the vvc-hybrid folder):
    python -m envs.mock_env
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from common.spec import (DT_H, EPISODE_LEN, STEPS_PER_DAY, N_OBJ, TAP_NEUTRAL,
                         make_spec, make_action, time_features, split_cont_name,
                         check_action,
                         V_BAND)                          # NEW 2026-12-07: V_BAND for the fake voltages

TARGET_TAP = 20
SWITCH_COST = 0.02
N_DAYS, N_TRAIN_DAYS = 576, 403                      # same split as the real data


class MockVVCEnv(gym.Env):
    """Same constructor arguments as the real VVCDEREnv; reward_mode and
    builtin_control are accepted (so make_env can pass them) but ignored."""
    metadata = {"render_modes": []}

    def __init__(self, feeder: str = "13", split: str = "train", cfg: dict = None,
                 reward_mode: str = None, builtin_control: bool = False,
                 term_scale=None):                         # NEW 2026-12-06 (Lu, experiment B)
        super().__init__()
        self.feeder = str(feeder)
        self.cfg = cfg
        # NEW 2026-12-06: same option as VVCDEREnv; multiplies r_vec, None = [1, 1, 1]
        self.term_scale = np.asarray([1.0, 1.0, 1.0] if term_scale is None else term_scale,
                                     dtype=np.float32)
        self.vvc_spec = make_spec(self.feeder)
        sp = self.vvc_spec
        self.n_reg = sum(1 for n in sp.disc_dims if n == 33)
        self.n_cap = sp.n_disc - self.n_reg
        self.kinds = [split_cont_name(n) for n in sp.cont_names]      # (kind, device, qty)
        self.n_ess = sum(1 for k, _, _ in self.kinds if k == "ess")
        self.n_pv = sum(1 for k, _, q in self.kinds if k == "pv" and q == "p")
        self.i_cos = sp.obs_names.index("cos_day")
        self.best_caps = np.array([1 - (i % 2) for i in range(self.n_cap)], dtype=np.int64)
        # --- OLD (until 2026-12-02): train and test only ---------------------
        # days = np.arange(N_DAYS)
        # self.days = {"train": days[:N_TRAIN_DAYS], "test": days[N_TRAIN_DAYS:], "all": days}[split]
        # --- NEW (2026-12-02): same train / val / test days as the real env --
        # (envs/profiles.split_days: val = every 6th of days 0-402, test = 403-575)
        from envs.profiles import split_days
        data = ((cfg or {}).get("env") or {}).get("data") or {}
        train_days, val_days, test_days = split_days(data.get("train_frac", 0.7),
                                                     data.get("val_every", 6))
        splits = {"train": train_days, "val": val_days, "test": test_days,
                  "all": np.arange(N_DAYS)}
        assert split in splits, f"split must be one of {list(splits)}, got '{split}'"
        self.days = splits[split]
        self.split = split

        self.observation_space = spaces.Box(-np.inf, np.inf, (sp.obs_dim,), np.float32)
        self.action_space = spaces.Dict({
            "disc": spaces.MultiDiscrete(np.array(sp.disc_dims)),
            "cont": spaces.Box(-1.0, 1.0, (sp.cont_dim,), np.float32)})
        self.day = self.t = None

    # ------------------------------------------------------------------ helpers
    def _obs(self) -> np.ndarray:
        # """Same layout as the real env (spec.py section 7). Example (13-bus, 15 values):   # OLD (until 2026-12-07)
        # [p_sub a b c, q_sub a b c, tap, cap1, cap2, soc, solar, cos_d, sin_d, cos_w, sin_w]"""
        """Same layout as the real env (spec.py section 7). Example (13-bus, 20 values):
        [p_sub a b c, q_sub a b c, tap, cap1, cap2, soc, solar, cos_d, sin_d, cos_w, sin_w,
         v_min, v_max, v_reg1, v_cap1, v_cap2]
        NEW 2026-12-07: the last 5 (13-bus) / 11 (123-bus) are fake voltages, scaled as
        (v - 1) / V_BAND: v_min 0.97 -> -0.6, v_max 1.03 -> +0.6, sensors 1.0 pu -> 0."""
        row = self.day * STEPS_PER_DAY + self.t
        noise = self.np_random.normal(0.0, 0.1, 6)                    # fake substation P, Q
        hour = self.t * DT_H
        solar = max(0.0, np.sin(np.pi * (hour - 6.0) / 12.0))         # fake sun 06:00-18:00
        parts = [0.4 + noise[:3], 0.1 + noise[3:],
                 (self.taps - TAP_NEUTRAL) / TAP_NEUTRAL, self.caps,
                 self.soc, np.full(self.n_pv, solar), time_features(row),
                 (np.array([0.97, 1.03]) - 1.0) / V_BAND,               # NEW 2026-12-07: fake v_min, v_max
                 np.zeros(self.n_reg + self.n_cap)]                     # NEW 2026-12-07: fake sensors at 1.0 pu
        return np.concatenate([np.asarray(p, dtype=np.float32) for p in parts])

    def best_cont(self, obs: np.ndarray) -> np.ndarray:
        """Best continuous action for this observation.
        Example at 00:00 (cos_day = 1): 13-bus -> [1, 0, 1, -1]"""
        out = []
        for kind, _, qty in self.kinds:
            if kind == "pv":
                out.append(1.0 if qty == "p" else 0.0)
            elif kind == "ess":
                out.append(float(obs[self.i_cos]))
            else:
                out.append(-1.0)
        return np.array(out, dtype=np.float32)

    def best_action(self, obs: np.ndarray) -> dict:
        """The known optimal action. Example (13-bus, 06:00): disc [20, 1, 0], cont [1, 0, 0, -1]"""
        disc = [TARGET_TAP] * self.n_reg + list(self.best_caps)
        return make_action(disc, self.best_cont(obs))

    # -------------------------------------------------------------- Gymnasium API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.day = int(options["day"]) if options and "day" in options \
            else int(self.np_random.choice(self.days))
        self.t = 0
        self.taps = np.full(self.n_reg, TAP_NEUTRAL, dtype=np.int64)
        self.caps = np.ones(self.n_cap, dtype=np.int64)
        self.soc = np.full(self.n_ess, 0.5)
        self._last_obs = self._obs()
        return self._last_obs, {"day": self.day, "t": self.t}

    def step(self, action):
        assert self.t is not None, "call reset() before step()"
        check_action(self.vvc_spec, action)
        disc = np.asarray(action["disc"], dtype=np.int64)
        cont = np.asarray(action["cont"], dtype=np.float32)
        taps, caps = disc[:self.n_reg], disc[self.n_reg:]

        n_switch = int(np.abs(taps - self.taps).sum() + np.abs(caps - self.caps).sum())
        err = cont - self.best_cont(self._last_obs)
        r_vec = np.array([
            -float(np.mean(err ** 2)),
            -SWITCH_COST * n_switch,
            -0.5 * (float(np.mean(taps != TARGET_TAP)) + float(np.mean(caps != self.best_caps))),
        ], dtype=np.float32)
        cost_raw = float(r_vec[0])                         # cost_usd stays unscaled
        r_vec *= self.term_scale                           # NEW 2026-12-06: [1, 1, 1] unless "_tsv-<f>"
        r = float(r_vec.sum())

        # fake battery: SOC follows the battery command a little
        ess_u = np.array([c for c, (k, _, _) in zip(cont, self.kinds) if k == "ess"])
        self.soc = np.clip(self.soc - 0.05 * ess_u, 0.1, 0.9)

        info = {   # every key of spec.INFO_KEYS, with fake but sensible values
            "r_vec": r_vec, "cost_usd": -100.0 * cost_raw, "price": 0.15,
            "p_sub_kw": 2000.0, "q_sub_kvar": 500.0, "loss_kw": 40.0,
            "p_pv_kw": np.zeros(self.n_pv), "p_curt_kw": np.zeros(self.n_pv),
            "p_ess_kw": 300.0 * ess_u, "soc": self.soc.copy(),
            "p_dg_kw": np.zeros(sum(1 for k, _, _ in self.kinds if k == "dg")),
            "taps": taps.copy(), "caps": caps.copy(), "n_switch": n_switch,
            "v_min": 0.97, "v_max": 1.03, "n_viol": int(np.sum(taps != TARGET_TAP)),
            "viol_mag": float(np.mean(taps != TARGET_TAP)) * 0.05,
            "converged": True, "day": self.day, "t": self.t,
        }
        self.taps, self.caps = taps.copy(), caps.copy()
        self.t += 1
        truncated = self.t >= EPISODE_LEN
        self._last_obs = self._obs()
        return self._last_obs, r, False, truncated, info


# =============================================================================
# SELF-TEST:  python -m envs.mock_env
# =============================================================================
if __name__ == "__main__":
    from common.spec import random_action, check_obs, check_info

    for feeder in ("13", "123"):
        env = MockVVCEnv(feeder=feeder)
        sp = env.vvc_spec
        rng = np.random.default_rng(0)
        returns = {}
        for name in ("random", "best"):
            obs, _ = env.reset(seed=0)
            check_obs(sp, obs)
            total, steps = 0.0, 0
            while True:
                a = random_action(sp, rng) if name == "random" else env.best_action(obs)
                obs, r, term, trunc, info = env.step(a)
                check_obs(sp, obs)
                check_info(info)
                assert abs(r - float(info["r_vec"].sum())) < 1e-5
                total, steps = total + r, steps + 1
                if term or trunc:
                    break
            assert steps == EPISODE_LEN and trunc
            returns[name] = total
        print(f"feeder {feeder}: obs {sp.obs_dim}, disc {sp.disc_dims}, cont {sp.cont_dim} | "
              f"day return: random {returns['random']:.1f}, best {returns['best']:.2f}")
        assert returns["best"] > returns["random"] + 10
    print("mock_env.py self-test passed")
