"""
baselines/rule_based.py — the rule-based reference policy (Animesh)
====================================================================
No learning. Matches the proposal:
  * regulators and capacitors follow the built-in OpenDSS controllers
    -> the env must be created with builtin_control=True
       (make_env_for_method("rule", ...) does this), so action["disc"] is ignored
  * PV injects all available power at unity power factor  (PV p = +1, q = 0)
  * the battery follows a fixed daily timetable:
        charge at full power    00:00-06:00  (cheap night price)
        discharge at full power 16:00-21:00  (peak price)
        idle otherwise
    (the env stops it at the SOC limits)
  * the diesel unit is off                                (DG p = -1)

The timetable can be changed in configs/base.yaml with an optional section
    rule: {charge_hours: [[0, 6]], discharge_hours: [[16, 21]]}

Self-test (run from the vvc-hybrid folder):
    python -m baselines.rule_based            (13-bus)
    python -m baselines.rule_based 123        (123-bus)
"""

import numpy as np

from common.spec import (VVCSpec, STEPS_PER_DAY, TAP_NEUTRAL, make_action, split_cont_name)
from common.agent_api import NonLearningAgent

DEFAULT_CHARGE_HOURS = [[0, 6]]
DEFAULT_DISCHARGE_HOURS = [[16, 21]]


def _in_hours(step: int, hour_ranges) -> bool:
    """True if this step of the day (0..47) falls in any [start, end) hour range."""
    hour = step / 2.0
    return any(start <= hour < end for start, end in hour_ranges)


class RuleBasedPolicy(NonLearningAgent):
    """Fixed policy. Only act() is needed; the rest comes from NonLearningAgent."""

    def __init__(self, spec: VVCSpec, cfg: dict, seed: int = 0):
        super().__init__(spec, cfg, seed)
        rule = cfg.get("rule", {}) or {}
        self.charge_hours = rule.get("charge_hours", DEFAULT_CHARGE_HOURS)
        self.discharge_hours = rule.get("discharge_hours", DEFAULT_DISCHARGE_HOURS)
        self.i_cos = spec.obs_names.index("cos_day")
        self.i_sin = spec.obs_names.index("sin_day")
        self.kinds = [split_cont_name(n) for n in spec.cont_names]   # (kind, device, quantity)
        # discrete part: ignored by the env in built-in control mode; neutral taps, caps on
        self.disc = [TAP_NEUTRAL if n == 33 else 1 for n in spec.disc_dims]

    def step_of_day(self, obs: np.ndarray) -> int:
        """Recover the step of the day (0..47) from the cos/sin time features."""
        angle = np.arctan2(obs[self.i_sin], obs[self.i_cos]) % (2 * np.pi)
        return int(round(angle / (2 * np.pi) * STEPS_PER_DAY)) % STEPS_PER_DAY

    def act(self, obs: np.ndarray, deterministic: bool = True) -> dict:
        step = self.step_of_day(obs)
        if _in_hours(step, self.charge_hours):
            ess_u = -1.0
        elif _in_hours(step, self.discharge_hours):
            ess_u = 1.0
        else:
            ess_u = 0.0
        cont = []
        for kind, _, qty in self.kinds:
            if kind == "pv":
                cont.append(1.0 if qty == "p" else 0.0)     # all solar, unity power factor
            elif kind == "ess":
                cont.append(ess_u)
            else:                                           # diesel
                cont.append(-1.0)                           # off
        return make_action(self.disc, cont)


# =============================================================================
# SELF-TEST
# =============================================================================
if __name__ == "__main__":
    import sys
    from common.agent_api import smoke_test_agent
    from envs import make_env_for_method
    from envs.vvc_der_env import load_config

    feeder = sys.argv[1] if len(sys.argv) > 1 else "13"
    cfg = load_config()
    cfg["method"] = "rule"
    env = make_env_for_method("rule", feeder=feeder, split="test", cfg=cfg)
    assert env.builtin_control, "rule-based policy needs builtin_control=True"
    policy = RuleBasedPolicy(env.vvc_spec, cfg, seed=0)
    smoke_test_agent(policy)

    # the policy must read the time of day correctly from the observation
    obs, _ = env.reset(options={"day": int(env.days[0])})
    for t in range(STEPS_PER_DAY):
        assert policy.step_of_day(obs) == t, f"time decoding wrong at step {t}"
        obs, r, term, trunc, info = env.step(policy.act(obs))
    print("time-of-day decoding: OK for all 48 steps")

    # run the first 5 test days and print daily totals
    print(" day   cost $   loss kWh  switch  viol steps  min V   SOC 06:00 / 16:00 / 21:00")
    for day in env.days[:5]:
        obs, _ = env.reset(options={"day": int(day)})
        cost = loss = sw = viol = 0.0
        vmin, soc = 9.0, {}
        for t in range(STEPS_PER_DAY):
            obs, r, term, trunc, info = env.step(policy.act(obs))
            cost += info["cost_usd"]
            loss += info["loss_kw"] * 0.5
            sw += info["n_switch"]
            viol += info["n_viol"] > 0
            vmin = min(vmin, info["v_min"])
            if t in (11, 31, 41):                           # end of 06:00, 16:00, 21:00 slots
                soc[t] = info["soc"][0]
        print(f"{int(day):4d}  {cost:7.0f}  {loss:8.1f}  {int(sw):6d}  {int(viol):10d}  {vmin:.3f}"
              f"   {soc[11]:.2f} / {soc[31]:.2f} / {soc[41]:.2f}")
    print("rule_based.py self-test passed")
