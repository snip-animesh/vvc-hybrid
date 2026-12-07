"""
plots/test_figures.py — tables and figures of the TEST-DAY results (Animesh)
=============================================================================
Input  (written by evaluate.py, one folder per run):
    results/<feeder>/<method>/seed<k>/test_steps.csv     one row per test step
Output:
    results/figures/<feeder>/summary_table.csv / .tex    main results table
    results/figures/<feeder>/fig_main.png / .pdf          rule vs DQN vs PPO vs SAC
    results/figures/<feeder>/fig_critic_ablation.*        multi vs single vs no-scaling
    results/figures/<feeder>/fig_loss_ablation.*          reward (1) vs loss-only reward
    results/figures/<feeder>/fig_tradeoff.*               cost vs voltage, voltage-weight sweep
    results/figures/<feeder>/fig_example_day.*            one test day, step by step

Usage (from the vvc-hybrid folder):
    python -m plots.test_figures --feeder 13
    python -m plots.test_figures --feeder 123
    python -m plots.test_figures --demo        # check this file now: makes small fake
                                               # results with the real 13-bus env in
                                               # results_demo/ and draws every figure

A figure whose runs do not exist yet is skipped with a message, so you can run
this at any time during the experiments.

The row format of test_steps.csv is defined HERE (info_to_row), and evaluate.py
uses the same function, so the writer and the reader can never disagree.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window (works on the server)
import matplotlib.pyplot as plt

from common.spec import DT_H, EPISODE_LEN

ROOT = Path(__file__).resolve().parents[1]

# =============================================================================
# 1. METHOD NAMES, LABELS AND COLOURS
# =============================================================================
# Colour follows the method everywhere (never its rank). The order below is a
# palette checked for colour-blind separation of neighbouring bars; method
# variants ("_loss", "_w3-...") use the colour of their base method.
METHOD_ORDER = ["rule", "dqn", "ppo_multi", "sac_multi",
                "ppo_single", "sac_single", "ppo_noscale", "sac_noscale"]
COLORS = {"rule": "#257de0", "dqn": "#f47230", "ppo_multi": "#00b894", "sac_multi": "#f2a600",
          "ppo_single": "#ee7fac", "sac_single": "#008a17",
          "ppo_noscale": "#6a4ce2", "sac_noscale": "#ec4647"}
LABELS = {"rule": "Rule-based", "dqn": "DQN", "ppo_multi": "PPO multi", "sac_multi": "SAC multi",
          "ppo_single": "PPO single", "sac_single": "SAC single",
          "ppo_noscale": "PPO no-scale", "sac_noscale": "SAC no-scale"}
NEUTRAL = "#9c9c9c"                         # loss-only bars, price line
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

MAIN_METHODS = ["rule", "dqn", "ppo_multi", "sac_multi"]
ABLATION_METHODS = ["ppo_multi", "sac_multi", "ppo_single", "sac_single", "ppo_noscale", "sac_noscale"]


def base_method(method: str) -> str:
    """Examples: 'sac_multi_loss' -> 'sac_multi',  'ppo_multi_w3-0.25' -> 'ppo_multi',
                 'dqn' -> 'dqn'"""
    return re.sub(r"(_loss|_w3-[0-9.]+)$", "", method)


def label(method: str) -> str:
    """Example: 'sac_multi_loss' -> 'SAC multi (loss-only)'"""
    b = base_method(method)
    text = LABELS.get(b, b)
    if method.endswith("_loss"):
        text += " (loss-only)"
    m = re.search(r"_w3-([0-9.]+)$", method)
    if m:
        text += f" (w3={m.group(1)})"
    return text


def color(method: str) -> str:
    return COLORS.get(base_method(method), NEUTRAL)


# =============================================================================
# 2. THE ROW FORMAT OF test_steps.csv
# =============================================================================
def info_to_row(info: dict, method: str, seed: int) -> dict:
    """One env.step info dict -> one flat CSV row. Arrays become one column per
    device, numbered from 0.
    Example (13-bus):
        info = {"cost_usd": 88.3, "soc": array([0.63]), "taps": array([18]),
                "caps": array([1, 0]), "r_vec": array([-0.88, 0., 0.]), ...}
        ->  {"method": "sac_multi", "seed": 0, "cost_usd": 88.3, "soc_0": 0.63,
             "taps_0": 18, "caps_0": 1, "caps_1": 0,
             "r_vec_0": -0.88, "r_vec_1": 0.0, "r_vec_2": 0.0, ...}"""
    row = {"method": method, "seed": int(seed)}
    for key, val in info.items():
        arr = np.asarray(val)
        if arr.ndim == 0:
            row[key] = arr.item()
        else:
            for i, v in enumerate(arr.ravel()):
                row[f"{key}_{i}"] = v.item()
    return row


def load_steps(results_root: Path, feeder: str) -> pd.DataFrame:
    """Every test_steps.csv of one feeder in one table.
    Example: results/13/sac_multi/seed0/test_steps.csv (8304 rows = 173 days x 48)
             + results/13/rule/seed0/test_steps.csv ...  ->  one DataFrame"""
    frames = []
    for csv in sorted((Path(results_root) / str(feeder)).glob("*/seed*/test_steps.csv")):
        df = pd.read_csv(csv)
        df["method"] = csv.parent.parent.name                    # folder names are the truth
        df["seed"] = int(csv.parent.name.replace("seed", ""))
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# =============================================================================
# 3. METRICS
# =============================================================================
def daily_metrics(steps: pd.DataFrame) -> pd.DataFrame:
    """One row per (method, seed, day).
    Example row:
        method sac_multi, seed 0, day 403, cost_usd 5120.4, loss_kwh 498.2,
        curt_kwh 35.0, switch_ops 6, viol_steps_pct 4.2, viol_mag 0.31, v_min 0.962
    where viol_steps_pct = % of the 48 steps with at least one node outside 1 +/- 0.05 pu"""
    df = steps.copy()
    curt_cols = [c for c in df.columns if c.startswith("p_curt_kw_")]
    df["curt_kw"] = df[curt_cols].sum(axis=1) if curt_cols else 0.0
    df["viol_step"] = (df["n_viol"] > 0).astype(float)
    g = df.groupby(["method", "seed", "day"])
    out = pd.DataFrame({
        "cost_usd": g["cost_usd"].sum(),
        "loss_kwh": g["loss_kw"].sum() * DT_H,
        "curt_kwh": g["curt_kw"].sum() * DT_H,
        "switch_ops": g["n_switch"].sum(),
        "viol_steps_pct": g["viol_step"].mean() * 100.0,
        "viol_mag": g["viol_mag"].sum(),
        "v_min": g["v_min"].min(),
    })
    return out.reset_index()


METRICS = [  # (column, title in tables/figures)
    ("cost_usd", "Cost ($/day)"),
    ("loss_kwh", "Loss (kWh/day)"),
    ("curt_kwh", "Curtailed (kWh/day)"),
    ("switch_ops", "Switching (ops/day)"),
    ("viol_steps_pct", "Violation steps (%)"),
    ("viol_mag", "Violation (pu/day)"),
]


def summarize(daily: pd.DataFrame) -> pd.DataFrame:
    """Average over test days for each seed, then mean and std over seeds.
    Example output (one row per method, columns <metric>_mean and <metric>_std):
        method     cost_usd_mean  cost_usd_std  ...  n_seeds
        rule           5318.0          0.0      ...     1
        sac_multi      5090.2         41.7      ...     5"""
    per_seed = daily.groupby(["method", "seed"]).mean(numeric_only=True).reset_index()
    rows = []
    for method, grp in per_seed.groupby("method"):
        row = {"method": method, "n_seeds": len(grp)}
        for col, _ in METRICS:
            row[f"{col}_mean"] = grp[col].mean()
            row[f"{col}_std"] = grp[col].std(ddof=0) if len(grp) > 1 else 0.0
        rows.append(row)
    s = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    s["_o"] = s["method"].map(lambda m: (order.get(base_method(m), 99), m))
    return s.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def write_table(summary: pd.DataFrame, out_dir: Path) -> None:
    """Main results table as CSV and LaTeX ("mean ± std" cells).
    Example LaTeX row:  SAC multi & 5090 $\\pm$ 42 & 498.2 $\\pm$ 3.1 & ... \\\\"""
    table = pd.DataFrame({"Method": [label(m) for m in summary["method"]]})
    for col, title in METRICS:
        fmt = "{:.0f}" if col == "cost_usd" else "{:.1f}" if col != "viol_mag" else "{:.3f}"
        table[title] = [f"{fmt.format(m)} ± {fmt.format(s)}"
                        for m, s in zip(summary[f"{col}_mean"], summary[f"{col}_std"])]
    table["Seeds"] = summary["n_seeds"].values
    table.to_csv(out_dir / "summary_table.csv", index=False)
    tex = table.copy()
    for _, title in METRICS:
        tex[title] = tex[title].str.replace("±", r"$\pm$", regex=False)
    with open(out_dir / "summary_table.tex", "w") as f:
        f.write(tex.to_latex(index=False, escape=False, column_format="l" + "c" * (len(tex.columns) - 1)))
    print(table.to_string(index=False))


# =============================================================================
# 4. FIGURE STYLE
# =============================================================================
def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.6, "savefig.bbox": "tight",
        "legend.frameon": False,
    })


def save(fig, out_dir: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  wrote {out_dir / name}.png/.pdf")


def fmt_value(v: float) -> str:
    """Short bar label. Examples: 5318.2 -> '5,318',  72.66 -> '72.7',  0.0123 -> '0.012'"""
    if abs(v) >= 100:
        return f"{v:,.0f}"
    if abs(v) >= 1:
        return f"{v:.1f}"
    return f"{v:.2g}"


def bar_panels(summary: pd.DataFrame, methods, metrics, title: str):
    """Small multiples: one panel per metric, one bar per method, error bar = std
    over seeds. Every panel has its own y-axis (never two scales on one axis).
    Value labels are drawn only when there are <= 4 bars; the exact numbers of
    every method are always in summary_table.csv / .tex.
    Example: methods [rule, dqn, ppo_multi, sac_multi] x metrics [cost, viol %, switching]
             -> 1 row of 3 panels, 4 bars each, method names under the bars."""
    s = summary.set_index("method")
    methods = [m for m in methods if m in s.index]
    width = 2.3 if len(methods) <= 4 else 2.9               # more bars -> wider panels
    fig, axes = plt.subplots(1, len(metrics), figsize=(width * len(metrics), 2.4))
    axes = np.atleast_1d(axes)
    x = np.arange(len(methods))
    for ax, (col, ttl) in zip(axes, metrics):
        mean = s.loc[methods, f"{col}_mean"].values
        std = s.loc[methods, f"{col}_std"].values
        ax.bar(x, mean, width=0.72, color=[color(m) for m in methods],
               edgecolor="white", linewidth=1.5)
        ax.errorbar(x, mean, yerr=std, fmt="none", ecolor=TEXT2, elinewidth=0.9, capsize=2.5)
        for xi, mi, si in zip(x, mean, std) if len(methods) <= 4 else []:   # labels only for <= 4 bars
            ax.annotate(fmt_value(mi), (xi, mi + si), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.set_title(ttl, loc="left", color=TEXT)
        ax.set_xticks(x, [LABELS.get(m, m) for m in methods], rotation=35, ha="right")
        ax.margins(y=0.15)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    return fig


# =============================================================================
# 5. THE FIGURES
# =============================================================================
def fig_main(summary, out_dir, feeder):
    """Rule-based vs DQN vs hybrid PPO vs hybrid SAC on the test days."""
    if not any(m in set(summary["method"]) for m in MAIN_METHODS):
        return print("  fig_main: no runs yet, skipped")
    fig = bar_panels(summary, MAIN_METHODS,
                     [("cost_usd", "Cost ($/day)"), ("viol_steps_pct", "Violation steps (%)"),
                      ("switch_ops", "Switching (ops/day)")],
                     f"IEEE {feeder}-bus, test days (mean ± std over seeds)")
    save(fig, out_dir, "fig_main")


def fig_critic_ablation(summary, out_dir, feeder):
    """Multi-critic with scaling vs single critic vs multi-critic without scaling."""
    present = [m for m in ABLATION_METHODS if m in set(summary["method"])]
    if len(present) < 2:
        return print("  fig_critic_ablation: needs >= 2 of", ABLATION_METHODS, "- skipped")
    fig = bar_panels(summary, ABLATION_METHODS,
                     [("cost_usd", "Cost ($/day)"), ("viol_steps_pct", "Violation steps (%)"),
                      ("switch_ops", "Switching (ops/day)")],
                     f"Critic ablation, IEEE {feeder}-bus")
    save(fig, out_dir, "fig_critic_ablation")


def fig_loss_ablation(summary, out_dir, feeder):
    """For each method with a '_loss' twin: reward (1) (solid) vs loss-only reward
    (same colour, lighter and hatched).
    Example: sac_multi vs sac_multi_loss on cost, loss and violations."""
    s = summary.set_index("method")
    pairs = [(m[:-5], m) for m in s.index if m.endswith("_loss") and m[:-5] in s.index]
    if not pairs:
        return print("  fig_loss_ablation: no '<method>_loss' runs yet, skipped")
    metrics = [("cost_usd", "Cost ($/day)"), ("loss_kwh", "Loss (kWh/day)"),
               ("viol_steps_pct", "Violation steps (%)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.3 * len(metrics), 2.4))
    x = np.arange(len(pairs))
    w = 0.36
    for ax, (col, ttl) in zip(axes, metrics):
        for j, (full, loss) in enumerate(pairs):
            for k, (m, alpha, hatch) in enumerate([(full, 1.0, None), (loss, 0.45, "///")]):
                mean, std = s.loc[m, f"{col}_mean"], s.loc[m, f"{col}_std"]
                ax.bar(j + (k - 0.5) * w, mean, width=w, color=color(full), alpha=alpha,
                       hatch=hatch, edgecolor="white", linewidth=1.5)
                ax.errorbar(j + (k - 0.5) * w, mean, yerr=std, fmt="none", ecolor=TEXT2,
                            elinewidth=0.9, capsize=2.5)
        ax.set_title(ttl, loc="left", color=TEXT)
        ax.set_xticks(x, [LABELS.get(f, f) for f, _ in pairs])
        ax.margins(y=0.15)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=TEXT2),
               plt.Rectangle((0, 0), 1, 1, facecolor=TEXT2, alpha=0.45, hatch="///", edgecolor="white")]
    fig.legend(handles, ["reward (1)", "loss-only reward"], loc="upper right", ncol=2)
    fig.suptitle(f"Loss-only ablation, IEEE {feeder}-bus", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out_dir, "fig_loss_ablation")


def fig_tradeoff(summary, out_dir, feeder, base_w3: float = 1.0):
    """Cost vs voltage violation as the voltage weight w3 changes.
    Points of one method: its base run (w3 = base_w3) and its '_w3-<v>' runs,
    joined in order of w3 and labelled with the w3 value. Rule-based is one
    reference point. Lower-left is better."""
    s = summary.set_index("method")
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    drawn = False
    for base in ("ppo_multi", "sac_multi"):
        pts = []
        if base in s.index:
            pts.append((base_w3, base))
        pts += [(float(m.split("_w3-")[1]), m) for m in s.index if m.startswith(base + "_w3-")]
        if len(pts) < 2:
            continue
        pts.sort()
        xs = [s.loc[m, "viol_mag_mean"] for _, m in pts]
        ys = [s.loc[m, "cost_usd_mean"] for _, m in pts]
        ax.errorbar(xs, ys, xerr=[s.loc[m, "viol_mag_std"] for _, m in pts],
                    yerr=[s.loc[m, "cost_usd_std"] for _, m in pts],
                    color=color(base), marker="o", markersize=6, capsize=2,
                    markeredgecolor="white", markeredgewidth=1.2, label=LABELS[base])
        for (w3, _), xi, yi in zip(pts, xs, ys):
            ax.annotate(f"w3={w3:g}", (xi, yi), xytext=(4, 4), textcoords="offset points",
                        fontsize=7, color=TEXT2)
        drawn = True
    if not drawn:
        plt.close(fig)
        return print("  fig_tradeoff: needs a base run and >= 1 '_w3-' run, skipped")
    if "rule" in s.index:
        ax.plot(s.loc["rule", "viol_mag_mean"], s.loc["rule", "cost_usd_mean"], marker="s",
                markersize=7, color=color("rule"), linestyle="none", markeredgecolor="white",
                label=LABELS["rule"])
    ax.set_xlabel("Voltage violation (pu/day)")
    ax.set_ylabel("Cost ($/day)")
    ax.grid(True, axis="both")
    ax.legend(loc="best")
    ax.set_title(f"Cost-violation trade-off, IEEE {feeder}-bus", loc="left", color=TEXT)
    fig.tight_layout()
    save(fig, out_dir, "fig_tradeoff")


def fig_example_day(steps, summary, out_dir, feeder, day=None, seed=0, methods=None):
    """One test day, every half-hour: price, tap of the first regulator, SOC and
    power of the first battery, diesel power. Rule-based vs the learned method
    with the lowest mean cost (or the methods given).
    Example: day 403, methods [rule, sac_multi] -> 5 stacked panels, 2 lines each."""
    have = set(steps["method"])
    if methods is None:
        learned = [m for m in MAIN_METHODS if m in have and m != "rule"]
        if not learned:
            return print("  fig_example_day: no learned method yet, skipped")
        best = min(learned, key=lambda m: summary.set_index("method").loc[m, "cost_usd_mean"])
        methods = [m for m in ("rule", best) if m in have]
    day = int(steps["day"].min()) if day is None else int(day)
    hours = np.arange(EPISODE_LEN) * DT_H
    panels = [("price", "Price ($/kWh)"), ("taps_0", "Tap, regulator 1"), ("soc_0", "SOC, battery 1"),
              ("p_ess_kw_0", "Battery (kW, + discharge)"), ("p_dg_kw_0", "Diesel (kW)")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(4.2, 6.2), sharex=True)
    for ax, (col, ttl) in zip(axes, panels):
        for m in methods:
            d = steps[(steps["method"] == m) & (steps["seed"] == (0 if m == "rule" else seed))
                      & (steps["day"] == day)].sort_values("t")
            if d.empty or col not in d:
                continue
            c = NEUTRAL if col == "price" else color(m)
            lw = 2.6 if (m == "rule" and col != "price") else 1.4   # rule wider underneath: overlaps stay visible
            ax.step(hours[:len(d)], d[col].values, where="post", color=c, linewidth=lw,
                    label=label(m))
            if col == "price":
                break                                            # same price for every method
        ax.set_title(ttl, loc="left", color=TEXT, fontsize=8)
        ax.grid(True, axis="both")
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=len(names), bbox_to_anchor=(1.0, 0.985))
    axes[-1].set_xlabel("Hour of day")
    axes[-1].set_xticks(range(0, 25, 4))
    fig.suptitle(f"Test day {day}, IEEE {feeder}-bus", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out_dir, "fig_example_day")


# =============================================================================
# 6. MAIN
# =============================================================================
def make_all(results_root: Path, feeder: str, out_dir: Path = None, day=None):
    style()
    steps = load_steps(results_root, feeder)
    if steps.empty:
        return print(f"no test_steps.csv found under {Path(results_root) / str(feeder)}")
    out_dir = Path(out_dir or Path(results_root) / "figures" / str(feeder))
    out_dir.mkdir(parents=True, exist_ok=True)
    daily = daily_metrics(steps)
    summary = summarize(daily)
    daily.to_csv(out_dir / "daily_metrics.csv", index=False)
    print(f"feeder {feeder}: {steps['method'].nunique()} methods, {len(steps)} test steps")
    write_table(summary, out_dir)
    fig_main(summary, out_dir, feeder)
    fig_critic_ablation(summary, out_dir, feeder)
    fig_loss_ablation(summary, out_dir, feeder)
    fig_tradeoff(summary, out_dir, feeder)
    fig_example_day(steps, summary, out_dir, feeder, day=day)


def make_demo_results(root: Path, n_days: int = 5, seeds=(0, 1, 2)) -> None:
    """FAKE results to check this file: the real 13-bus env run with the
    rule-based policy, and with 'noisy rule' policies under the other method
    names (random actions with a method-specific probability). The numbers mean
    nothing; only the file format and the figures are being checked."""
    from envs import make_env_for_method
    from envs.vvc_der_env import load_config
    from baselines.rule_based import RuleBasedPolicy
    from common.spec import random_action

    cfg = load_config()
    methods = METHOD_ORDER + ["ppo_multi_loss", "sac_multi_loss", "ppo_multi_w3-0.25",
                              "ppo_multi_w3-4", "sac_multi_w3-0.25", "sac_multi_w3-4"]
    for k, method in enumerate(methods):
        env = make_env_for_method(method, "13", "test", cfg)
        policy = RuleBasedPolicy(env.vvc_spec, cfg)
        p_rand = 0.0 if method == "rule" else 0.05 + 0.03 * (k % 6)
        for seed in ((0,) if method == "rule" else seeds):
            rng = np.random.default_rng(100 * k + seed)
            rows = []
            for day in env.days[:n_days]:
                obs, _ = env.reset(options={"day": int(day)})
                for _ in range(EPISODE_LEN):
                    a = random_action(env.vvc_spec, rng) if rng.random() < p_rand else policy.act(obs)
                    obs, r, term, trunc, info = env.step(a)
                    rows.append(info_to_row(info, method, seed))
            d = root / "13" / method / f"seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(d / "test_steps.csv", index=False)
    print(f"demo results written to {root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeder", default="13")
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--day", type=int, default=None, help="test day for fig_example_day")
    ap.add_argument("--demo", action="store_true", help="make fake results and draw them")
    args = ap.parse_args()
    if args.demo:
        demo_root = ROOT / "results_demo"
        make_demo_results(demo_root)
        make_all(demo_root, "13")
    else:
        make_all(Path(args.results), args.feeder, day=args.day)
