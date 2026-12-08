"""sigma trajectories of the b2 seed-0 runs -> text table + figure.
Usage: python sigma_traj.py <results/b2/13> <out_dir>"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
RUNS = {"sac_multi": "sigma", "sac_multi_loss": "sigma",   # sac_noscale logs sigma = 1 (not computed)
        "ppo_multi": "adv_std", "ppo_noscale": "adv_std", "ppo_multi_loss": "adv_std"}
TERMS = ["cost", "switch", "volt"]
STEPS = [10_000, 30_000, 50_000, 100_000, 150_000, 200_000, 300_000, 400_000, 500_000, 600_000]

def load(m):
    d = root / m / "seed0"
    u = pd.read_csv(d / "update_log.csv")
    e = pd.read_csv(d / "eval_log.csv")
    w = json.load(open(d / "config.json"))["train"]["w"]
    col = RUNS[m]
    s = u[["env_step"] + [f"{col}_{i}" for i in range(3)]].copy()
    s.columns = ["step", *TERMS]
    for i, t in enumerate(TERMS[1:], 1):
        s[f"r_{t}"] = s["cost"] / s[t]                 # sigma_cost / sigma_i
        s[f"eff_{t}"] = w[i] / w[0] * s[f"r_{t}"]      # effective weight relative to cost
    s["floor"] = 0.01 * s[TERMS].max(axis=1)
    s["volt_x025"] = 0.25 * s["volt"]
    s = s.merge(e.rename(columns={"env_step": "step"})[["step", "test_switch_per_day",
                                                         "test_viol_freq", "test_cost_per_day"]],
                on="step", how="left")
    return s, w

lines = []
data = {}
for m in RUNS:
    if not (root / m / "seed0" / "update_log.csv").exists():
        continue
    s, w = load(m)
    data[m] = s
    note = {"sac": "SAC: sigma_i = EMA(0.99) of batch std of E_d[Q^(i)] (after floor), mean over the 10k interval",
            "ppo": "PPO: adv_std_i = std of A^(i) over a rollout (before floor), mean over the 10k interval"}[m[:3]]
    lines += [f"== {m}  (w = {w}; {note})",
              f"{'step':>7} {'s_cost':>8} {'s_sw':>8} {'s_volt':>8} | {'cost/sw':>8} {'cost/volt':>9} | "
              f"{'eff_sw':>7} {'eff_volt':>8} | {'0.25*s_v':>8} {'floor':>7} bind | {'sw/day':>7} {'viol%':>6} {'cost$':>7}"]
    for st in STEPS:
        r = s[s.step == st]
        if r.empty:
            continue
        r = r.iloc[0]
        lines.append(f"{st:>7} {r.cost:8.3f} {r.switch:8.3f} {r.volt:8.3f} | {r.r_switch:8.1f} {r.r_volt:9.1f} | "
                     f"{r.eff_switch:7.1f} {r.eff_volt:8.1f} | {r.volt_x025:8.3f} {r.floor:7.3f} "
                     f"{'YES ' if r.volt_x025 < r.floor else 'no  '} | {r.test_switch_per_day:7.1f} "
                     f"{r.test_viol_freq:6.1f} {r.test_cost_per_day:7.0f}")
    lines.append(f"last logged step: {int(s.step.max())}")
    lines.append("")
lines += ["cost/sw, cost/volt = sigma_cost / sigma_i;  eff_i = (w_i / w_cost) * sigma_cost / sigma_i",
          "  = weight of term i relative to cost after the per-term scaling (only used by *_multi; noscale logs it but uses sigma = 1).",
          "0.25*s_v vs floor: term-scale group f = 0.25 check (floor = 0.01 * max_j sigma_j); in *_multi_loss term 0 is network loss, not cost.",
          "sw/day, viol%, cost$: the val evaluation at that step (30 val days)."]
txt = "\n".join(lines)
(out / "sigma_trajectories.txt").write_text(txt)
print(txt)

fig, ax = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
colors = {"cost": "#2b6cb0", "switch": "#c05621", "volt": "#2f855a"}
for row, algo in enumerate(["sac", "ppo"]):
    m = f"{algo}_multi"
    if m not in data:
        continue
    s = data[m]
    a = ax[row, 0]
    for t in TERMS:
        a.plot(s.step / 1e3, s[t], label=f"σ_{t}", color=colors[t])
    a.plot(s.step / 1e3, s.floor, "k:", label="floor 0.01·max")
    a.plot(s.step / 1e3, s.volt_x025, "--", color=colors["volt"], alpha=.6, label="0.25·σ_volt")
    a.set_yscale("log"); a.set_title(f"{m}: σ per term"); a.set_xlabel("env step (k)"); a.legend(fontsize=8)
    a = ax[row, 1]
    for mm, ls in [(m, "-"), (f"{algo}_multi_loss", "--")]:
        if mm in data:
            for t in ["switch", "volt"]:
                a.plot(data[mm].step / 1e3, data[mm][f"eff_{t}"], ls, color=colors[t], label=f"{mm} eff_{t}")
    a.set_yscale("log"); a.set_title("effective weight relative to cost"); a.set_xlabel("env step (k)"); a.legend(fontsize=8)
    a = ax[row, 2]
    for mm in [m, f"{algo}_noscale", f"{algo}_single", f"{algo}_multi_loss"]:
        p = root / mm / "seed0" / "eval_log.csv"
        if p.exists():
            e = pd.read_csv(p)
            e = e[e.env_step > 0]
            a.plot(e.env_step / 1e3, e.test_switch_per_day, label=mm)
    a.set_title("switches/day on val during training"); a.set_xlabel("env step (k)"); a.legend(fontsize=8)
fig.savefig(out / "sigma_trajectories.png", dpi=120)
print("saved", out / "sigma_trajectories.png")
