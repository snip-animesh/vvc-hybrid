"""
envs/vvc_der_env.py — the feeder environment (Animesh)
=======================================================
IEEE 13- or 123-bus feeder in OpenDSS with regulators, capacitors, PV,
batteries and diesel. One step = one static power flow for 30 minutes.
Follows common/spec.py exactly (action, observation, reward, info).

    from envs.vvc_der_env import VVCDEREnv
    env = VVCDEREnv(feeder="13", split="train")
    obs, info = env.reset(seed=0)
    obs, r, terminated, truncated, info = env.step(action)

Modes:
    builtin_control=False : the agent sets taps and capacitors (Controlmode=OFF)
    builtin_control=True  : OpenDSS's own RegControl/CapControl decide
                            (Controlmode=STATIC); action["disc"] is ignored.
                            Used by the rule-based baseline.
    reward_mode="cost"    : reward (1) of the proposal
    reward_mode="loss"    : loss-only ablation (cost term = price of losses)
    term_scale=[a, b, c]  : r_vec multiplied term by term (default None = [1, 1, 1]);
                            "_tsv-<f>" methods, term-scale invariance test (2026-12-06).
                            Only r_vec / r change; cost_usd, n_switch, viol_mag ... do not.

Self-test (run from the vvc-hybrid folder):
    python -m envs.vvc_der_env
"""

import contextlib
import os
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import opendssdirect as dss
import yaml

from common.spec import (DT_H, EPISODE_LEN, STEPS_PER_DAY, N_OBJ, OBJ_VOLT, V_BAND,
                         TAP_NEUTRAL, FEEDER_DEVICES, make_spec, tap_to_ratio,
                         split_cont_name, time_features, check_action, INFO_KEYS,
                         DEAD_ZONE)                       # NEW 2026-12-07: DEAD_ZONE (batch 2)
from envs import devices, profiles
from envs.env_utils import load_info

ROOT = Path(__file__).resolve().parents[1]                 # the vvc-hybrid folder
FEEDER_FILES = {"13": "envs/dss_13/IEEE13Nodeckt.dss",
                "123": "envs/dss_123/IEEE123Master.dss"}
BASE_KVA = 5000.0                                           # same as the original repo

# OpenDSS is ONE engine per Python process. We compile a feeder only once and
# remember which one; a second env of the same feeder shares it safely because
# every step re-sets all inputs. Two different feeders in one process is refused.
_COMPILED_FEEDER = None


@contextlib.contextmanager
def _in_root():
    """env_utils.load_info opens files with paths relative to vvc-hybrid."""
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        yield
    finally:
        os.chdir(old)


def load_config(path: str = "configs/base.yaml") -> dict:
    p = Path(path)
    with open(p if p.is_absolute() else ROOT / p) as f:
        return yaml.safe_load(f)


class VVCDEREnv(gym.Env):
    metadata = {"render_modes": []}

    # =========================================================================
    # SETUP
    # =========================================================================
    def __init__(self, feeder: str = "13", split: str = "train", cfg: dict = None,
                 reward_mode: str = None, builtin_control: bool = False,
                 term_scale=None):                         # NEW 2026-12-06 (Lu, experiment B)
        super().__init__()
        self.feeder = str(feeder)
        self.cfg = cfg if cfg is not None else load_config()
        ecfg = self.cfg["env"]
        self.reward_mode = reward_mode or ecfg.get("reward_mode", "cost")
        assert self.reward_mode in ("cost", "loss"), "reward_mode must be 'cost' or 'loss'"
        self.builtin_control = bool(builtin_control)
        # NEW 2026-12-06 (Lu, experiment B): factors for (cost, switch, volt) of r_vec; None = no scaling
        self.term_scale = np.asarray([1.0, 1.0, 1.0] if term_scale is None else term_scale,
                                     dtype=np.float32)
        assert self.term_scale.shape == (N_OBJ,), "term_scale needs one factor per objective"

        # ---- the contract ----
        self.vvc_spec = make_spec(self.feeder)
        names = FEEDER_DEVICES[self.feeder]
        self.reg_names, self.cap_names = names["reg"], names["cap"]
        self.pv_names, self.ess_names, self.dg_names = names["pv"], names["ess"], names["dg"]
        self.dev = devices.DEVICES[self.feeder]

        # ---- costs and battery settings from the config ----
        self.c = ecfg["cost"]
        self.scale = float(ecfg["reward_scale"])
        self.export_paid = bool(ecfg.get("export_paid", False))
        self.fail_penalty = float(ecfg.get("nonconverge_penalty", 10.0))
        b = ecfg["battery"]
        self.soc_init, self.soc_min, self.soc_max = b["soc_init"], b["soc_min"], b["soc_max"]
        self.eta_c, self.eta_d = b["eta_c"], b["eta_d"]

        # ---- OpenDSS circuit ----
        self._compile_circuit()
        self.reg_xf, self.reg_wdg = self._regulator_transformers()
        self.v_mask = self._voltage_nodes()
        # NEW 2026-12-07 (batch 2): the node each RegControl / CapControl measures
        # Example (13-bus): sensor_nodes ['rg60.1', '692.1', '684.3'], sensor_idx [3, 21, 30]
        self.sensor_nodes, self.sensor_idx = self._sensor_nodes()

        # ---- data ----
        with _in_root():
            self.load_base, _ = load_info(self.feeder)          # name -> (kW, kvar)
        self.load_names = list(self.load_base.keys())
        self.load_kw = np.array([v[0] for v in self.load_base.values()])
        self.load_kvar = np.array([v[1] for v in self.load_base.values()])
        ami = profiles.load_profile(self.feeder, ecfg["data"]["load_file"])
        self.load_mult = ami[:, :len(self.load_names)]           # one column per load, as in the repo
        self.solar = profiles.solar_profile(ecfg["data"]["solar_file"])
        self.price = profiles.price_by_step(ecfg["price"])
        # --- OLD (until 2026-12-02): train and test only ---------------------
        # train_days, test_days = profiles.split_days(ecfg["data"]["train_frac"])
        # self.days = {"train": train_days, "test": test_days,
        #              "all": np.concatenate([train_days, test_days])}[split]
        # --- NEW (2026-12-02, pilot issue 3): train / val / test -------------
        # val = every 6th day of the first 70% (configs: env.data.val_every)
        train_days, val_days, test_days = profiles.split_days(
            ecfg["data"]["train_frac"], ecfg["data"].get("val_every", 6))
        splits = {"train": train_days, "val": val_days, "test": test_days,
                  "all": np.sort(np.concatenate([train_days, val_days, test_days]))}
        assert split in splits, f"split must be one of {list(splits)}, got '{split}'"
        self.days = splits[split]
        self.split = split

        # ---- Gymnasium spaces ----
        sp = self.vvc_spec
        self.observation_space = spaces.Box(-np.inf, np.inf, (sp.obs_dim,), np.float32)
        self.action_space = spaces.Dict({
            "disc": spaces.MultiDiscrete(np.array(sp.disc_dims)),
            "cont": spaces.Box(-1.0, 1.0, (sp.cont_dim,), np.float32)})

        # ---- episode state (set in reset) ----
        self.day = None
        self.t = None
        self.taps = self.caps = self.soc = None
        self.p_sub_ph = self.q_sub_ph = None
        self.v_ext = self.v_sens = None          # NEW 2026-12-07: last (v_min, v_max) and sensor voltages, pu

    def _compile_circuit(self):
        global _COMPILED_FEEDER
        if _COMPILED_FEEDER is not None and _COMPILED_FEEDER != self.feeder:
            raise RuntimeError(f"feeder {_COMPILED_FEEDER} is already loaded in this process; "
                               f"run the {self.feeder}-bus feeder in a separate process")
        if _COMPILED_FEEDER is None:
            dss.Text.Command("Clear")
            dss.Text.Command(f"Redirect {ROOT / FEEDER_FILES[self.feeder]}")
            for cmd in devices.all_commands(self.feeder):
                dss.Text.Command(cmd)
            dss.Text.Command("Set Controlmode=OFF")
            dss.Solution.Solve()
            assert dss.Solution.Converged(), "base case power flow did not converge"
            _COMPILED_FEEDER = self.feeder
        # names in spec.py must exist in the feeder
        regs, caps = dss.RegControls.AllNames(), dss.Capacitors.AllNames()
        assert all(r in regs for r in self.reg_names), f"spec regulators {self.reg_names} not in {regs}"
        assert all(c in caps for c in self.cap_names), f"spec capacitors {self.cap_names} not in {caps}"

    def _regulator_transformers(self):
        """The transformer (and winding) each RegControl drives. In the 123-bus
        feeder controller 'creg1' drives transformer 'reg1' (the repo's bug)."""
        xf, wdg = [], []
        for r in self.reg_names:
            dss.RegControls.Name(r)
            xf.append(dss.RegControls.Transformer())
            wdg.append(dss.RegControls.TapWinding())
        return xf, wdg

    # ---- NEW (2026-12-07, batch 2): the controllers' sensor nodes -------------
    @staticmethod
    def _ptphase(element: str) -> int:
        """The PT phase a controller measures, e.g. _ptphase("RegControl.reg1") -> 1.
        It counts the conductors of the monitored terminal (1 = the first one).
        MAX / MIN / AVG would mean several phases: not used in our feeders, so refused."""
        dss.Text.Command(f"? {element}.PTphase")
        val = dss.Text.Result().strip()
        if not val.isdigit() or int(val) < 1:
            raise ValueError(f"{element}: PTphase = '{val}' (MAX/MIN/AVG are not supported)")
        return int(val)

    @staticmethod
    def _terminal_node(terminal: int, conductor: int) -> str:
        """Node name 'bus.phase' of the ACTIVE element's terminal and conductor.
        Example: Line.684611 (one phase, c), terminal 1, conductor 1 -> '684.3'"""
        buses = dss.CktElement.BusNames()
        n_cond = dss.CktElement.NumConductors()
        phase = dss.CktElement.NodeOrder()[(terminal - 1) * n_cond + (conductor - 1)]
        return f"{buses[terminal - 1].split('.')[0].lower()}.{phase}"

    def _sensor_nodes(self):
        """The node each built-in controller measures, regulators first, then
        capacitors (spec order), and its index in dss.Circuit.AllBusMagPu().
          regulator: the bus of its regulated winding, phase PTphase
          capacitor: the CapControl's MonitoredObj / MonitoredTerm, phase PTphase
        Example (13-bus): ['rg60.1', '692.1', '684.3']
                (123-bus): ['150r.1', '9r.1', '25r.1', '25r.3', '160r.1',
                            '82.1', '87.1', '89.2', '91.3']"""
        nodes = []
        for r in self.reg_names:
            dss.RegControls.Name(r)
            if dss.RegControls.MonitoredBus():
                raise ValueError(f"RegControl {r} uses a remote MonitoredBus: not supported")
            xf, wdg = dss.RegControls.Transformer(), dss.RegControls.Winding()
            pt = self._ptphase(f"RegControl.{r}")
            dss.Circuit.SetActiveElement(f"Transformer.{xf}")
            nodes.append(self._terminal_node(wdg, pt))
        cap_ctrl = {}                                  # capacitor name -> its CapControl
        for c in dss.CapControls.AllNames():
            dss.CapControls.Name(c)
            cap_ctrl[dss.CapControls.Capacitor().lower()] = c
        for cap in self.cap_names:
            assert cap in cap_ctrl, f"capacitor {cap} has no CapControl"
            dss.CapControls.Name(cap_ctrl[cap])
            obj, term = dss.CapControls.MonitoredObj(), dss.CapControls.MonitoredTerm()
            pt = self._ptphase(f"CapControl.{cap_ctrl[cap]}")
            dss.Circuit.SetActiveElement(obj)
            nodes.append(self._terminal_node(term, pt))
        all_nodes = [n.lower() for n in dss.Circuit.AllNodeNames()]
        missing = [n for n in nodes if n not in all_nodes]
        assert not missing, f"sensor nodes {missing} not found in the circuit"
        return nodes, np.array([all_nodes.index(n) for n in nodes], dtype=np.int64)

    def _read_voltages(self):
        """After a converged power flow: (v_all, v) = every node's voltage and the
        nodes used in the voltage terms, pu. Also stores v_ext and v_sens for the
        next observation. Example: v_ext [0.962, 1.047], v_sens [1.031, 1.004, 0.998]"""
        v_all = np.array(dss.Circuit.AllBusMagPu())
        v = v_all[self.v_mask]
        self.v_ext = np.array([v.min(), v.max()])
        self.v_sens = v_all[self.sensor_idx]
        return v_all, v
    # ---- end NEW -------------------------------------------------------------

    def _voltage_nodes(self):
        """True for every node used in the voltage terms (all nodes except the
        source bus, whose voltage is fixed)."""
        dss.Circuit.SetActiveElement("Vsource.source")
        src = dss.CktElement.BusNames()[0].split(".")[0].lower()
        return np.array([not n.lower().startswith(src + ".") for n in dss.Circuit.AllNodeNames()])

    # =========================================================================
    # OPENDSS INPUTS AND OUTPUTS
    # =========================================================================
    def _row(self, t=None) -> int:
        return self.day * STEPS_PER_DAY + (self.t if t is None else t)

    def _set_loads(self, row: int):
        m = self.load_mult[row]
        for i, name in enumerate(self.load_names):
            dss.Loads.Name(name)
            dss.Loads.kW(self.load_kw[i] * m[i])
            dss.Loads.kvar(self.load_kvar[i] * m[i])

    def _set_taps_caps(self, taps, caps):
        for xf, w, tap in zip(self.reg_xf, self.reg_wdg, taps):
            dss.Transformers.Name(xf)
            dss.Transformers.Wdg(w)
            dss.Transformers.Tap(tap_to_ratio(tap))
        for name, s in zip(self.cap_names, caps):
            dss.Capacitors.Name(name)
            dss.Capacitors.States([int(s)])

    def _read_taps_caps(self):
        taps = []
        for r in self.reg_names:
            dss.RegControls.Name(r)
            taps.append(dss.RegControls.TapNumber() + TAP_NEUTRAL)
        caps = []
        for c in self.cap_names:
            dss.Capacitors.Name(c)
            caps.append(dss.Capacitors.States()[0])
        return np.array(taps, dtype=np.int64), np.array(caps, dtype=np.int64)

    @staticmethod
    def _element_pq(element: str):
        """(P, Q) injected by an element into the grid, summed over phases (kW, kvar)."""
        dss.Circuit.SetActiveElement(element)
        p = dss.CktElement.Powers()
        nph = dss.CktElement.NumPhases()
        return -sum(p[0:2 * nph:2]), -sum(p[1:2 * nph:2])

    def _apply_cont(self, cont: np.ndarray, row: int):
        """Turn the agent's numbers in [-1, 1] into device set-points (section 5
        of spec.py). Returns the planned powers; the battery is clipped by SOC."""
        g = float(self.solar[row])
        plan = {"pv_avail": [], "pv_p": [], "ess_p": [], "dg_p": []}
        u = dict(zip(self.vvc_spec.cont_names, cont.astype(float)))
        for name in self.pv_names:
            d = self.dev["pv"][name]
            # frac = (u[f"{name}_p"] + 1.0) / 2.0                           # OLD (until 2026-12-07)
            frac = min(1.0, (u[f"{name}_p"] + 1.0) / (2.0 - DEAD_ZONE))    # NEW 2026-12-07: u >= 0.9 -> all used
            p_avail = d["pmpp"] * g
            p_set = frac * p_avail
            q_set = u[f"{name}_q"] * np.sqrt(max(d["kva"] ** 2 - p_set ** 2, 0.0))
            dss.Text.Command(f"PVSystem.{name}.irradiance={g}")
            dss.Text.Command(f"PVSystem.{name}.%Pmpp={100.0 * frac * g}")
            dss.Text.Command(f"PVSystem.{name}.kvar={q_set}")
            plan["pv_avail"].append(p_avail)
            plan["pv_p"].append(p_set)
        for i, name in enumerate(self.ess_names):
            d = self.dev["ess"][name]
            p = u[f"{name}_p"] * d["kw_rated"]
            e = d["kwh_rated"]
            max_dis = max(0.0, (self.soc[i] - self.soc_min) * e * self.eta_d / DT_H)
            max_ch = max(0.0, (self.soc_max - self.soc[i]) * e / (self.eta_c * DT_H))
            p = min(p, max_dis) if p >= 0 else -min(-p, max_ch)
            dss.Text.Command(f"Storage.{name}.%stored={100.0 * self.soc[i]}")
            dss.Text.Command(f"Storage.{name}.kW={p}")
            plan["ess_p"].append(p)
        for name in self.dg_names:
            # p = (u[f"{name}_p"] + 1.0) / 2.0 * self.dev["dg"][name]["kw_max"]     # OLD (until 2026-12-07)
            p = max(0.0, (u[f"{name}_p"] + 1.0 - DEAD_ZONE) / (2.0 - DEAD_ZONE)) \
                * self.dev["dg"][name]["kw_max"]                    # NEW 2026-12-07: u <= -0.9 -> off
            dss.Text.Command(f"Generator.{name}.kW={p}")
            plan["dg_p"].append(p)
        return {k: np.array(v, dtype=np.float64) for k, v in plan.items()}

    def _solve(self, row, taps, caps, cont, builtin):
        """Set everything for one half-hour and run the power flow."""
        self._set_loads(row)
        self._set_taps_caps(taps, caps)            # builtin: controllers start from here
        plan = self._apply_cont(cont, row)
        dss.Text.Command("Set Controlmode=STATIC" if builtin else "Set Controlmode=OFF")
        dss.Solution.Solve()
        return plan, bool(dss.Solution.Converged())

    def _substation(self):
        dss.Circuit.SetActiveElement("Vsource.source")
        p = dss.CktElement.Powers()
        return -np.array(p[0:6:2]), -np.array(p[1:6:2])          # per phase kW, kvar

    # =========================================================================
    # OBSERVATION
    # =========================================================================
    def _obs(self) -> np.ndarray:
        row = self._row()
        parts = [self.p_sub_ph / (BASE_KVA / 3.0),
                 self.q_sub_ph / (BASE_KVA / 3.0),
                 (self.taps - TAP_NEUTRAL) / TAP_NEUTRAL,
                 self.caps,
                 self.soc,
                 np.full(len(self.pv_names), self.solar[row]),
                 time_features(row),
                 (self.v_ext - 1.0) / V_BAND,           # NEW 2026-12-07: item 8, v_min / v_max
                 (self.v_sens - 1.0) / V_BAND]          # NEW 2026-12-07: item 9, sensor voltages
        return np.concatenate([np.asarray(x, dtype=np.float32) for x in parts])

    # =========================================================================
    # GYMNASIUM API
    # =========================================================================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "day" in options:
            self.day = int(options["day"])
        else:
            self.day = int(self.np_random.choice(self.days))
        self.t = 0
        # --- OLD (until 2026-12-02): every day started at tap 16, caps ON, and the
        #     jump from there at t = 0 was counted as switching (pilot issue 1) ---
        # self.taps = np.full(len(self.reg_names), TAP_NEUTRAL, dtype=np.int64)
        # self.caps = np.ones(len(self.cap_names), dtype=np.int64)
        self.soc = np.full(len(self.ess_names), self.soc_init, dtype=np.float64)

        # one power flow with idle DERs (PV fully used, battery and diesel off)
        # so the first observation has a real substation P, Q
        idle = np.zeros(self.vvc_spec.cont_dim, dtype=np.float32)
        for k, name in enumerate(self.vvc_spec.cont_names):
            kind, _, qty = split_cont_name(name)
            idle[k] = {"pv": 1.0 if qty == "p" else 0.0, "ess": 0.0, "dg": -1.0}[kind]
        # _, ok = self._solve(self._row(), self.taps, self.caps, idle, builtin=False)
        # if ok:
        #     self.p_sub_ph, self.q_sub_ph = self._substation()
        # else:
        #     self.p_sub_ph = self.q_sub_ph = np.zeros(3)

        # --- NEW (2026-12-02, pilot issue 1): start the day where OpenDSS's own
        #     regulator/capacitor controllers put the equipment at 00:00 ---------
        # The controllers start their search from tap 16 / caps ON and settle for
        # the first half-hour (idle DERs). The positions they choose become the
        # day's starting state, the same for every method on that day. Switching
        # at t = 0 is then counted only for a REAL move away from it:
        # an agent that keeps these taps/caps pays nothing.
        taps0 = np.full(len(self.reg_names), TAP_NEUTRAL, dtype=np.int64)
        caps0 = np.ones(len(self.cap_names), dtype=np.int64)
        _, ok = self._solve(self._row(), taps0, caps0, idle, builtin=True)
        if ok:
            self.taps, self.caps = self._read_taps_caps()
            self.p_sub_ph, self.q_sub_ph = self._substation()
            self._read_voltages()                  # NEW 2026-12-07: voltages of the 00:00 power flow
        else:                                      # rare: fall back to the old start
            self.taps, self.caps = taps0, caps0
            self.p_sub_ph = self.q_sub_ph = np.zeros(3)
            self.v_ext = np.ones(2)                # NEW 2026-12-07: fallback 1.0 pu
            self.v_sens = np.ones(len(self.sensor_idx))
        dss.Text.Command("Set Controlmode=OFF")    # the agent is in control from step 1
        return self._obs(), {"day": self.day, "t": self.t}

    def step(self, action):
        assert self.t is not None, "call reset() before step()"
        check_action(self.vvc_spec, action)
        row = self._row()
        disc = np.asarray(action["disc"], dtype=np.int64)
        cont = np.asarray(action["cont"], dtype=np.float32)
        n_reg = len(self.reg_names)

        if self.builtin_control:
            taps_in, caps_in = self.taps, self.caps               # controllers start from last state
        else:
            taps_in, caps_in = disc[:n_reg], disc[n_reg:]
        plan, ok = self._solve(row, taps_in, caps_in, cont, self.builtin_control)

        taps, caps = self._read_taps_caps() if ok else (taps_in, caps_in)
        n_switch = int(np.abs(taps - self.taps).sum() + np.abs(caps - self.caps).sum())
        price = float(self.price[self.t])

        if ok:
            p_ph, q_ph = self._substation()
            p_sub, q_sub = float(p_ph.sum()), float(q_ph.sum())
            loss_kw = dss.Circuit.Losses()[0] / 1000.0
            # v = np.array(dss.Circuit.AllBusMagPu())[self.v_mask]   # OLD (until 2026-12-07)
            _, v = self._read_voltages()       # NEW 2026-12-07: same v, and stores v_ext / v_sens for the next obs
            excess = np.maximum(0.0, np.abs(v - 1.0) - V_BAND)
            viol_mag, n_viol = float(excess.sum()), int((excess > 0).sum())
            v_min, v_max = float(v.min()), float(v.max())
            p_pv = np.array([self._element_pq(f"PVSystem.{n}")[0] for n in self.pv_names])
            p_ess = np.array([self._element_pq(f"Storage.{n}")[0] for n in self.ess_names])
            p_dg = np.array([self._element_pq(f"Generator.{n}")[0] for n in self.dg_names])
        else:
            p_ph, q_ph = self.p_sub_ph, self.q_sub_ph            # keep last measurement
            # (NEW 2026-12-07: v_ext / v_sens are not touched either, so the obs keeps the last values)
            p_sub = q_sub = loss_kw = v_min = v_max = viol_mag = float("nan")
            n_viol = 0
            p_pv, p_ess, p_dg = plan["pv_p"], plan["ess_p"], plan["dg_p"]
        p_curt = np.maximum(plan["pv_avail"] - p_pv, 0.0)

        # ---- money of this step (always the true operating cost) ----
        grid_kw = p_sub if self.export_paid else max(p_sub, 0.0)
        cost_usd = (price * grid_kw
                    + self.c["c_dg"] * p_dg.sum()
                    + self.c["c_curt"] * p_curt.sum()
                    + self.c["c_deg"] * np.abs(p_ess).sum()) * DT_H

        # ---- reward vector (cost, switch, volt), scaled ----
        r_vec = np.zeros(N_OBJ, dtype=np.float32)
        if ok:
            r1_usd = cost_usd if self.reward_mode == "cost" else self.c["c_loss"] * loss_kw * DT_H
            r_vec[0] = -r1_usd / self.scale
            r_vec[1] = -self.c["c_sw"] * n_switch / self.scale
            r_vec[2] = -self.c["c_v"] * viol_mag / self.scale
        else:
            r_vec[OBJ_VOLT] = -self.fail_penalty                   # power flow collapsed
        r_vec *= self.term_scale                                   # [1, 1, 1] unless "_tsv-<f>"
        r = float(r_vec.sum())

        # ---- battery SOC update (in Python; OpenDSS does not track it here) ----
        for i, name in enumerate(self.ess_names):
            e = self.dev["ess"][name]["kwh_rated"]
            p = plan["ess_p"][i]
            p_ch, p_dis = max(-p, 0.0), max(p, 0.0)
            self.soc[i] = np.clip(self.soc[i] + (self.eta_c * p_ch - p_dis / self.eta_d) * DT_H / e,
                                  0.0, 1.0)

        info = {
            "r_vec": r_vec, "cost_usd": float(cost_usd), "price": price,
            "p_sub_kw": p_sub, "q_sub_kvar": q_sub, "loss_kw": float(loss_kw),
            "p_pv_kw": p_pv, "p_curt_kw": p_curt, "p_ess_kw": p_ess,
            "soc": self.soc.copy(), "p_dg_kw": p_dg,
            "taps": taps.copy(), "caps": caps.copy(), "n_switch": n_switch,
            "v_min": v_min, "v_max": v_max, "n_viol": n_viol, "viol_mag": viol_mag,
            "converged": ok, "day": self.day, "t": self.t,
        }

        # ---- move to the next half-hour ----
        self.taps, self.caps = taps, caps
        self.p_sub_ph, self.q_sub_ph = p_ph, q_ph
        self.t += 1
        terminated = not ok
        truncated = (self.t >= EPISODE_LEN) and not terminated
        return self._obs(), r, terminated, truncated, info


# =============================================================================
# SELF-TEST:  python -m envs.vvc_der_env            (13-bus)
#             python -m envs.vvc_der_env 123        (123-bus, separate run)
# =============================================================================
if __name__ == "__main__":
    import sys
    import time
    from common.spec import random_action, check_obs, check_info, make_action

    feeder = sys.argv[1] if len(sys.argv) > 1 else "13"
    cfg = load_config()
    env = VVCDEREnv(feeder=feeder, split="train", cfg=cfg)
    sp = env.vvc_spec
    print(f"feeder {feeder}: obs {sp.obs_dim}, disc {sp.disc_dims}, cont {sp.cont_names}")
    print(f"train days {len(env.days)}, loads {len(env.load_names)}, nodes in voltage terms {env.v_mask.sum()}")
    print(f"sensor nodes {env.sensor_nodes}")    # NEW 2026-12-07

    # 1) one random day: shapes, keys, reward sum, episode length, SOC limits
    obs, info = env.reset(seed=0)
    check_obs(sp, obs)
    rng = np.random.default_rng(0)
    steps, t0 = 0, time.time()
    while True:
        obs, r, term, trunc, info = env.step(random_action(sp, rng))
        check_obs(sp, obs)
        check_info(info)
        assert abs(r - float(info["r_vec"].sum())) < 1e-4, "r must equal r_vec.sum()"
        assert np.all(info["soc"] >= env.soc_min - 1e-6) and np.all(info["soc"] <= env.soc_max + 1e-6), "SOC out of limits"
        steps += 1
        if term or trunc:
            break
    assert trunc and steps == EPISODE_LEN, f"episode ended after {steps} steps (expected 48, truncated)"
    print(f"random day {info['day']}: 48 steps OK, {1000 * (time.time() - t0) / steps:.1f} ms/step")

    # 2) a fixed day with neutral taps, caps on, idle DERs: print a few hours
    n_reg = len(env.reg_names)
    idle = [1.0 if n.endswith("_p") and n.startswith("pv") else (-1.0 if n.startswith("dg") else 0.0)
            for n in sp.cont_names]
    neutral = make_action([TAP_NEUTRAL] * n_reg + [1] * len(env.cap_names), idle)
    obs, _ = env.reset(options={"day": 100})
    print(" t  price  P_sub kW  loss kW  PV kW  v_min  v_max  n_viol  cost $   r_vec")
    for t in range(EPISODE_LEN):
        obs, r, term, trunc, info = env.step(neutral)
        if t % 8 == 0 or t == 47:
            print(f"{t:2d}  {info['price']:.2f}  {info['p_sub_kw']:8.1f}  {info['loss_kw']:7.1f}  "
                  f"{info['p_pv_kw'].sum():5.0f}  {info['v_min']:.3f}  {info['v_max']:.3f}  "
                  f"{info['n_viol']:6d}  {info['cost_usd']:6.1f}   {np.round(info['r_vec'], 3)}")

    # 3) battery: full discharge for 10 steps must stop at soc_min
    obs, _ = env.reset(options={"day": 100})
    k = sp.cont_names.index(f"{env.ess_names[0]}_p")
    dis = np.array(idle, dtype=np.float32)
    dis[k] = 1.0
    for _ in range(10):
        obs, r, term, trunc, info = env.step(make_action(neutral["disc"], dis))
    print(f"battery after 10 full-discharge steps: SOC {info['soc'][0]:.3f} (min {env.soc_min}), "
          f"P {info['p_ess_kw'][0]:.1f} kW")

    # 4) a tap change is counted as switching
    obs, _ = env.reset(options={"day": 100})
    env.step(neutral)
    moved = neutral["disc"].copy()
    moved[0] += 3
    obs, r, term, trunc, info = env.step(make_action(moved, idle))
    assert info["n_switch"] == 3, f"expected 3 switching steps, got {info['n_switch']}"
    print(f"tap +3 -> n_switch {info['n_switch']}, taps {info['taps']}")

    # 5) rule-based mode: OpenDSS controllers move the taps/caps themselves
    env_rule = VVCDEREnv(feeder=feeder, split="test", cfg=cfg, builtin_control=True)
    obs, _ = env_rule.reset(options={"day": int(env_rule.days[0])})
    total_sw = 0
    for t in range(EPISODE_LEN):
        obs, r, term, trunc, info = env_rule.step(neutral)
        total_sw += info["n_switch"]
    print(f"built-in control, test day {info['day']}: taps {info['taps']}, caps {info['caps']}, "
          f"switch ops {total_sw}, v_min {info['v_min']:.3f}")

    # 6) the same seed gives the same day
    d1 = VVCDEREnv(feeder=feeder, cfg=cfg).reset(seed=7)[1]["day"]
    d2 = VVCDEREnv(feeder=feeder, cfg=cfg).reset(seed=7)[1]["day"]
    assert d1 == d2, "same seed must give the same day"
    print("vvc_der_env.py self-test passed")
