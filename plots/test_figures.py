"""
plots/test_figures.py — tables and figures of the TEST-DAY results (Animesh)
=============================================================================
Input  (written by evaluate.py, one folder per run):
    results/<feeder>/<method>/seed<k>/test_steps.csv     one row per test step
Output  (figures/ sits NEXT TO results/, see figures_root(); a tag gets figures/<tag>/):
    figures/<feeder>/summary_table.txt / .tex         every method, every metric (text table)
    figures/<feeder>/table_main.txt                   rule vs DQN vs PPO vs SAC
    figures/<feeder>/table_critic_ablation.txt        multi vs single vs no-scaling
    figures/<feeder>/table_loss_ablation.txt          reward (1) vs loss-only reward
    figures/<feeder>/fig_tradeoff.png                 cost vs voltage, voltage-weight sweep
    figures/<feeder>/fig_return_breakdown.png         each method's -Return = cost + switching + voltage
    figures/<feeder>/fig_cost_violation.png           cost + switching vs violation, iso-Return lines
    figures/<feeder>/fig_daily_diff.png               per-day Return minus rule-based (box plots)
    figures/<feeder>/fig_example_day.png              one typical test day, rule vs multi agents
    figures/<feeder>/daily_metrics.csv                one row per (method, seed, day)
The .txt tables are fixed-width text, grouped in blocks, "mean ± std over seeds" cells.

Usage (from the vvc-hybrid folder):
    python -m plots.test_figures --feeder 13
    python -m plots.test_figures --feeder 123
    python -m plots.test_figures --results results/pilot2 --split val
                                               # val_steps.csv (evaluate.py --split val) ->
                                               # figures/pilot2/13_val/
    python -m plots.test_figures --demo        # check this file now: makes small fake
                                               # results with the real 13-bus env in
                                               # results_demo/ and draws every figure

A table or figure whose runs do not exist yet is skipped with a message, so you can run
this at any time during the experiments.

The row format of test_steps.csv is defined HERE (info_to_row), and evaluate.py
uses the same function, so the writer and the reader can never disagree.
"""

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window (works on the server)
import matplotlib.colors
import matplotlib.ticker
import matplotlib.lines
import matplotlib.transforms
import matplotlib.pyplot as plt

from common.spec import DT_H, EPISODE_LEN

ROOT = Path(__file__).resolve().parents[1]

# Penalty prices of reward (1), used for the test return of every method, so that methods
# trained with another reward (loss-only, w3 != 1) are scored on the same scale.
_COST = yaml.safe_load(open(ROOT / "configs" / "base.yaml"))["env"]["cost"]
C_SW, C_V = float(_COST["c_sw"]), float(_COST["c_v"])          # 37.5 $/step, 187.5 $/pu
# 2026-12-09 (Lu): the Return is the WEIGHTED objective with the base w of base.yaml (the w PPO / SAC /
# DQN optimise and val_score uses), the same for every method: W_COST * cost + P_SW * switches + P_V * viol.
W_BASE = [float(x) for x in yaml.safe_load(open(ROOT / "configs" / "base.yaml"))["train"]["w"]]   # [1, 0.5, 1]
W_COST = W_BASE[0]
P_SW, P_V = W_BASE[1] * C_SW, W_BASE[2] * C_V                 # weighted prices: 18.75 $/op, 187.5 $/pu

# =============================================================================
# 1. METHOD NAMES, LABELS AND COLOURS
# =============================================================================
# Colour follows the method everywhere (never its rank). Okabe-Ito based palette (2026-12-07,
# Lu: restyle), checked with the dataviz validator: lightness band, chroma and colour-blind
# separation pass in METHOD_ORDER; rule-based is a neutral dark grey (the reference).
# Second channel so colour is never alone: line style = critic variant (multi solid, single
# dashed, no-scale dotted, loss-only dash-dot), marker = algorithm (rule square, DQN diamond,
# PPO circle, SAC triangle). Variants ("_loss", "_w3-...") use the colour of their base method.
METHOD_ORDER = ["rule", "dqn", "ppo_multi", "sac_multi",
                "ppo_single", "sac_single", "ppo_noscale", "sac_noscale"]
COLORS = {"rule": "#3b3b3b", "dqn": "#cc79a7", "ppo_multi": "#0072b2", "sac_multi": "#d55e00",
          "ppo_single": "#56b4e9", "sac_single": "#e69f00",
          "ppo_noscale": "#009e73", "sac_noscale": "#6b4c9a"}
# fig_cost_violation ONLY (2026-12-09, Lu): colour = critic variant, SHARED by PPO and SAC
# (shape tells PPO circle / SAC triangle apart): multi blue, single yellow, no-scale green,
# loss-only red. Figures that put PPO and SAC in one panel (learning curves, example day,
# trade-off) keep COLORS above. Validator (all pairs, with DQN pink): lightness, chroma,
# normal-vision pass; CVD and yellow contrast only WARN.
VARIANT_COLORS = {"multi": "#0072b2", "single": "#e69f00", "noscale": "#009e73", "loss": "#d55e00"}
LABELS = {"rule": "Rule-based", "dqn": "DQN", "ppo_multi": "PPO multi", "sac_multi": "SAC multi",
          "ppo_single": "PPO single", "sac_single": "SAC single",
          "ppo_noscale": "PPO no-scale", "sac_noscale": "SAC no-scale"}
NEUTRAL = "#a6a6a6"                         # price line, iso-Return lines
TEXT, TEXT2, GRID, AXIS = "#222222", "#5c5c5c", "#ececec", "#9e9e9e"
FONT = ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"]   # Helvetica metrics, as in IEEE figures

MAIN_METHODS = ["rule", "dqn", "ppo_multi", "sac_multi"]
ABLATION_METHODS = ["ppo_multi", "sac_multi", "ppo_single", "sac_single", "ppo_noscale", "sac_noscale"]


def base_method(method: str) -> str:
    """Examples: 'sac_multi_loss' -> 'sac_multi',  'ppo_multi_w3-0.25' -> 'ppo_multi',
                 'sac_single_tsv-4' -> 'sac_single',  'dqn' -> 'dqn'"""
    return re.sub(r"(_loss|_w3-[0-9.]+|_tsv-[0-9.]+)$", "", method)


def label(method: str) -> str:
    """Example: 'sac_multi_loss' -> 'SAC multi (loss-only)'"""
    b = base_method(method)
    text = LABELS.get(b, b)
    if method.endswith("_loss"):
        text += " (loss-only)"
    m = re.search(r"_w3-([0-9.]+)$", method)
    if m:
        text += f" (w3={m.group(1)})"
    m = re.search(r"_tsv-([0-9.]+)$", method)
    if m:
        text += f" (volt x{m.group(1)})"
    return text


def color(method: str) -> str:
    return COLORS.get(base_method(method), NEUTRAL)


def variant_color(method: str) -> str:
    """Colour by critic variant, same for PPO and SAC (fig_cost_violation only).
    Examples: 'ppo_multi' / 'sac_multi' -> blue, 'sac_multi_loss' -> red, 'rule' -> grey"""
    if method.endswith("_loss"):
        return VARIANT_COLORS["loss"]
    b = base_method(method)
    if b.startswith(("ppo_", "sac_")):
        return VARIANT_COLORS[b.split("_", 1)[1]]
    return color(method)


def linestyle(method: str):
    """Critic variant -> line style. Examples: 'ppo_multi' -> '-', 'sac_single' -> dashed,
    'ppo_noscale' -> dotted, 'sac_multi_loss' -> dash-dot, 'rule' / 'dqn' -> '-'"""
    if method.endswith("_loss"):
        return (0, (5, 1.5, 1, 1.5))
    b = base_method(method)
    return {"single": (0, (4, 1.6)), "noscale": (0, (1, 1.3))}.get(b.split("_")[-1], "-")


def marker(method: str) -> str:
    """Algorithm -> marker. Examples: 'rule' -> 's', 'dqn' -> 'D', 'ppo_*' -> 'o', 'sac_*' -> '^'"""
    b = base_method(method)
    return {"rule": "s", "dqn": "D"}.get(b, "o" if b.startswith("ppo") else "^")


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


def load_steps(results_root: Path, feeder: str, split: str = "test") -> pd.DataFrame:
    """Every <split>_steps.csv (test_steps.csv / val_steps.csv) of one feeder in one table.
    Example: results/13/sac_multi/seed0/test_steps.csv (8304 rows = 173 days x 48)
             + results/13/rule/seed0/test_steps.csv ...  ->  one DataFrame"""
    frames = []
    for csv in sorted((Path(results_root) / str(feeder)).glob(f"*/seed*/{split}_steps.csv")):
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
    where viol_steps_pct = % of the 48 steps with at least one node outside 1 +/- 0.05 pu
    and   return_usd = -(W_COST * cost + P_SW * switch_ops + P_V * viol_mag), the unscaled
          weighted return of reward (1) with the base w = [1, 0.5, 1] (P_SW = 0.5 * C_SW)"""
    df = steps.copy()
    curt_cols = [c for c in df.columns if c.startswith("p_curt_kw_")]
    df["curt_kw"] = df[curt_cols].sum(axis=1) if curt_cols else 0.0
    df["viol_step"] = (df["n_viol"] > 0).astype(float)
    df["ret_usd"] = -(W_COST * df["cost_usd"] + P_SW * df["n_switch"] + P_V * df["viol_mag"])
    g = df.groupby(["method", "seed", "day"])
    out = pd.DataFrame({
        "return_usd": g["ret_usd"].sum(),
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
    ("return_usd", "Return ($/day)"),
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


def figures_root(results_root) -> Path:
    """Where the tables/figures of a results root go: a folder figures/ NEXT TO results/.
    Examples:  results          -> figures
               results/pilot2   -> figures/pilot2      (a tag, train.py --tag pilot2)
               results/mock     -> figures/mock
               results_demo     -> figures/results_demo   (any root outside results/)"""
    r = Path(results_root).resolve()
    main = (ROOT / "results").resolve()
    if r == main:
        return ROOT / "figures"
    if main in r.parents:
        return ROOT / "figures" / r.relative_to(main)
    return ROOT / "figures" / r.name


def cell(summary_row, col: str) -> str:
    """'mean ± std' text of one metric. Example: cost 7875.2, std 0 -> '7875 ± 0'"""
    fmt = "{:.0f}" if col in ("cost_usd", "return_usd") else "{:.1f}" if col != "viol_mag" else "{:.3f}"
    return f"{fmt.format(summary_row[f'{col}_mean'])} ± {fmt.format(summary_row[f'{col}_std'])}"


def text_table(title: str, columns, blocks) -> str:
    """Fixed-width text table, grouped in blocks separated by dashed lines.
    columns: header names; the first two are the group and the method (left aligned),
             the others are right aligned.
    blocks : [(group name, [[method, cell, cell, ...], ...]), ...]; the group name is
             written on the first row of its block only.
    Example:
        ==========================================================
          MAIN RESULTS | feeder = 13 | split = test | 2026-12-06 14:00:00
        ==========================================================
         Group      Method        Cost ($/day)   Seeds
        ----------------------------------------------------------
         Baseline   Rule-based        7875 ± 0       1
                    DQN              8166 ± 39       5
        ----------------------------------------------------------"""
    rows = [[g if i == 0 else ""] + list(r) for g, rs in blocks for i, r in enumerate(rs)]
    widths = [max(len(str(x)) for x in [columns[j]] + [r[j] for r in rows]) for j in range(len(columns))]

    def line(vals):
        out = []
        for j, (v, w) in enumerate(zip(vals, widths)):
            out.append(f"{v:<{w}}" if j < 2 else f"{v:>{w}}")
        return " " + "   ".join(out)

    head = line(columns)
    width = max(len(head) + 1, len(title) + 4)
    lines = ["=" * width, f"  {title} | {time.strftime('%Y-%m-%d %H:%M:%S')}", "=" * width, head, "-" * width]
    for g, rs in blocks:
        for i, r in enumerate(rs):
            lines.append(line([g if i == 0 else ""] + list(r)))
        lines.append("-" * width)
    return "\n".join(lines) + "\n"


def save_text(text: str, out_dir: Path, name: str) -> None:
    with open(out_dir / name, "w") as f:
        f.write(text)
    print(text, end="")
    print(f"  wrote {out_dir / name}")


def group_of(method: str) -> str:
    """Block of a method in the summary table. Examples: 'rule' -> 'Baseline',
    'ppo_multi_w3-4' -> 'PPO', 'sac_single' -> 'SAC'"""
    b = base_method(method)
    return "Baseline" if b in ("rule", "dqn") else b.split("_")[0].upper()


def write_table(summary: pd.DataFrame, out_dir: Path, feeder="13", split="test") -> None:
    """Main results table: every method, every metric, as fixed-width text (summary_table.txt,
    blocks Baseline / PPO / SAC) and LaTeX (summary_table.tex), "mean ± std" cells.
    Example LaTeX row:  SAC multi & 5090 $\\pm$ 42 & 498.2 $\\pm$ 3.1 & ... \\\\"""
    table = pd.DataFrame({"Method": [label(m) for m in summary["method"]]})
    for col, title in METRICS:
        table[title] = [cell(r, col) for _, r in summary.iterrows()]
    table["Seeds"] = summary["n_seeds"].values
    blocks = {}
    for (_, r), (_, t) in zip(summary.iterrows(), table.iterrows()):
        blocks.setdefault(group_of(r["method"]), []).append([str(v) for v in t.values])
    order = ["Baseline", "PPO", "SAC"]
    blocks = [(g, blocks[g]) for g in order + sorted(set(blocks) - set(order)) if g in blocks]
    save_text(text_table(f"SUMMARY | feeder = {feeder} | split = {split}",
                         ["Group"] + list(table.columns), blocks), out_dir, "summary_table.txt")
    tex = table.copy()
    for _, title in METRICS:
        tex[title] = tex[title].str.replace("±", r"$\pm$", regex=False)
    with open(out_dir / "summary_table.tex", "w") as f:
        f.write(tex.to_latex(index=False, escape=False, column_format="l" + "c" * (len(tex.columns) - 1)))


# =============================================================================
# 4. FIGURE STYLE
# =============================================================================
def style():
    """Paper style, NO figure titles (Lu): Helvetica-like sans (Nimbus Sans), 11 pt, light grid, only the
    left and bottom axes, thin outward ticks, 1.5 pt lines with round ends."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "mathtext.fontset": "custom",
        "mathtext.rm": FONT[0], "mathtext.it": f"{FONT[0]}:italic", "axes.unicode_minus": True,
        "font.size": 11, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlepad": 6,
        "axes.titlelocation": "left", "axes.titlecolor": TEXT,
        "axes.labelsize": 11.5, "axes.labelcolor": TEXT, "axes.labelpad": 4,
        "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 10.5,
        "text.color": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.major.width": 0.8,
        "ytick.major.width": 0.8, "xtick.major.pad": 3, "ytick.major.pad": 3,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round", "lines.solid_joinstyle": "round",
        "patch.linewidth": 0.6, "legend.frameon": False, "legend.handlelength": 2.4,
        "legend.columnspacing": 1.4, "legend.handletextpad": 0.5,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.bbox": "tight",
        "savefig.pad_inches": 0.18,      # white margin round every figure (Lu) "figure.dpi": 100,
    })


def save(fig, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.png", dpi=300)               # PNG only (Lu, 2026-12-07)
    plt.close(fig)
    print(f"  wrote {out_dir / name}.png")


# =============================================================================
# 5. THE FIGURES
# =============================================================================
TABLE_METRICS = [("return_usd", "Return ($/day)"), ("cost_usd", "Cost ($/day)"), ("viol_steps_pct", "Violation steps (%)"),
                 ("switch_ops", "Switching (ops/day)")]


def _rows(s, methods, metrics, names=None):
    """[[name, cell, cell, ..., seeds], ...] for the methods present in the summary s (indexed by method)."""
    return [[(names or {}).get(m, label(m))] + [cell(s.loc[m], c) for c, _ in metrics] + [str(int(s.loc[m, "n_seeds"]))]
            for m in methods if m in s.index]


def table_main(summary, out_dir, feeder, split="test"):
    """Rule-based vs DQN vs hybrid PPO vs hybrid SAC (was fig_main): cost, violation steps,
    switching, mean ± std over seeds."""
    s = summary.set_index("method")
    rows = _rows(s, MAIN_METHODS, TABLE_METRICS)
    if not rows:
        return print("  table_main: no runs yet, skipped")
    cols = ["Group", "Method"] + [t for _, t in TABLE_METRICS] + ["Seeds"]
    save_text(text_table(f"MAIN RESULTS | feeder = {feeder} | split = {split}", cols, [("Main", rows)]),
              out_dir, "table_main.txt")


def table_critic_ablation(summary, out_dir, feeder, split="test"):
    """Multi-critic with scaling vs single critic vs multi-critic without scaling (was
    fig_critic_ablation), one block per algorithm."""
    s = summary.set_index("method")
    present = [m for m in ABLATION_METHODS if m in s.index]
    if len(present) < 2:
        return print("  table_critic_ablation: needs >= 2 of", ABLATION_METHODS, "- skipped")
    blocks = [(algo.upper(), _rows(s, [f"{algo}_multi", f"{algo}_single", f"{algo}_noscale"], TABLE_METRICS))
              for algo in ("ppo", "sac")]
    cols = ["Group", "Method"] + [t for _, t in TABLE_METRICS] + ["Seeds"]
    save_text(text_table(f"CRITIC ABLATION | feeder = {feeder} | split = {split}", cols,
                         [b for b in blocks if b[1]]), out_dir, "table_critic_ablation.txt")


def table_loss_ablation(summary, out_dir, feeder, split="test"):
    """For each method with a '_loss' twin: reward (1) vs loss-only reward (was
    fig_loss_ablation), on cost, network loss and violation steps.
    Example block:  SAC multi | reward (1) ... / loss-only reward ..."""
    s = summary.set_index("method")
    pairs = [(m[:-5], m) for m in s.index if m.endswith("_loss") and m[:-5] in s.index]
    if not pairs:
        return print("  table_loss_ablation: no '<method>_loss' runs yet, skipped")
    metrics = [("return_usd", "Return ($/day)"), ("cost_usd", "Cost ($/day)"), ("loss_kwh", "Loss (kWh/day)"),
               ("viol_steps_pct", "Violation steps (%)")]
    blocks = [(LABELS.get(full, full), _rows(s, [full, loss], metrics,
                                              {full: "reward (1)", loss: "loss-only reward"}))
              for full, loss in pairs]
    cols = ["Group", "Reward"] + [t for _, t in metrics] + ["Seeds"]
    save_text(text_table(f"LOSS-ONLY ABLATION | feeder = {feeder} | split = {split}", cols, blocks),
              out_dir, "table_loss_ablation.txt")


def fig_tradeoff(summary, out_dir, feeder, base_w3: float = 1.0):
    """Cost and switching vs voltage violation as the voltage weight w3 changes
    (2026-12-07: right panel with switching added, Lu).
    Two panels sharing the x axis (voltage violation, pu/day):
        left : cost ($/day)          right: switching (ops/day)
    Points of one method: its base run (w3 = base_w3) and its '_w3-<v>' runs,
    joined in order of w3, the w3 value written at both ends only; x axis log; multi-critic solid,
    single-critic dashed. Rule-based is one reference point. Lower-left is better."""
    s = summary.set_index("method")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    panels = [("cost_usd", "Cost ($/day)"), ("switch_ops", "Switching (ops/day)")]
    drawn = False
    for base in ("ppo_multi", "sac_multi", "ppo_single", "sac_single"):
        pts = []
        if base in s.index:
            pts.append((base_w3, base))
        pts += [(float(m.split("_w3-")[1]), m) for m in s.index if m.startswith(base + "_w3-")]
        if len(pts) < 2:
            continue
        pts.sort()
        xs = [s.loc[m, "viol_mag_mean"] for _, m in pts]
        for ax, (col, _) in zip(axes, panels):
            ys = [s.loc[m, f"{col}_mean"] for _, m in pts]
            ax.errorbar(xs, ys, xerr=[s.loc[m, "viol_mag_std"] for _, m in pts],
                        yerr=[s.loc[m, f"{col}_std"] for _, m in pts],
                        color=color(base), marker=marker(base), markersize=6, capsize=0,
                        elinewidth=0.8, linestyle=linestyle(base),
                        markeredgecolor="white", markeredgewidth=1.0, label=LABELS[base])
            for k in (0, -1):                       # w3 label only at the two ends (Lu, 2026-12-07)
                ax.annotate(f"w3={pts[k][0]:g}", (xs[k], ys[k]), xytext=(4, 4),
                            textcoords="offset points", fontsize=9.5, color=color(base))
        drawn = True
    if not drawn:
        plt.close(fig)
        return print("  fig_tradeoff: needs a base run and >= 1 '_w3-' run, skipped")
    for ax, (col, ylabel) in zip(axes, panels):
        if "rule" in s.index:
            ax.plot(s.loc["rule", "viol_mag_mean"], s.loc["rule", f"{col}_mean"], marker=marker("rule"),
                    markersize=7, color=color("rule"), linestyle="none", markeredgecolor="white",
                    label=LABELS["rule"])
        ax.set_xscale("log")                        # violation spans 0.3 .. 13 pu/day (Lu, 2026-12-07)
        ax.set_xlabel("Voltage violation (pu/day, log scale)")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="both", which="major")
    axes[0].legend(loc="best")
    fig.tight_layout()
    save(fig, out_dir, "fig_tradeoff")


EXAMPLE_METHODS = ["rule", "ppo_multi", "sac_multi"]


def median_day(steps, method, seed=0) -> int:
    """The day whose Return gain of `method` over rule-based is closest to the median
    gain over all days, i.e. a typical day, not the best or the worst one.
    Example: ppo_multi, median gain +150 $/day -> day 471 (gain +152)"""
    d = daily_metrics(steps[steps["method"].isin(["rule", method])])
    r = d[d["method"] == "rule"].groupby("day")["return_usd"].mean()
    m = d[(d["method"] == method) & (d["seed"] == seed)].set_index("day")["return_usd"]
    gain = (m - r).dropna()
    return int((gain - gain.median()).abs().idxmin())


def fig_example_day(steps, summary, out_dir, feeder, day=None, seed=0, methods=None, split="test"):
    """One day, every half-hour, rule-based vs the multi-critic agents (EXAMPLE_METHODS), in two
    columns (left: price, voltage, tap, capacitors; right: SOC, battery, diesel, legend):
    price, node voltage range (v_min / v_max with the 0.95-1.05 band), tap of the first
    regulator, capacitor steps in service, SOC and power of the first battery, diesel power.
    The day is the median-gain day of the first learned method (median_day), unless given.
    Example: day None, methods [rule, ppo_multi, sac_multi] -> 7 stacked panels"""
    have = set(steps["method"])
    methods = [m for m in (methods or EXAMPLE_METHODS) if m in have]
    learned = [m for m in methods if m != "rule"]
    if not learned:
        return print("  fig_example_day: no learned method yet, skipped")
    if day is None:
        day = median_day(steps, learned[0], seed) if "rule" in have else int(steps["day"].min())
    day = int(day)
    hours = np.arange(EPISODE_LEN) * DT_H
    cap_cols = [c for c in steps.columns if c.startswith("caps_")]
    panels = [("price", "Price\n($/kWh)"), ("volt", "Voltage\nrange (pu)"),
              ("taps_0", "Tap,\nregulator 1"), ("caps", "Capacitor\nsteps on"),
              ("soc_0", "SOC,\nbattery 1"), ("p_ess_kw_0", "Battery (kW,\n+ discharge)"),
              ("p_dg_kw_0", "Diesel\n(kW)")]
    fig, grid = plt.subplots(4, 2, figsize=(12, 7.6), sharex=True)   # two columns (Lu)
    axes = list(grid[:, 0]) + list(grid[:3, 1])                  # left: grid side, right: storage/diesel
    for ax, (col, ttl) in zip(axes, panels):
        if col == "volt":
            ax.axhspan(0.95, 1.05, color="#e8f1f8", linewidth=0)       # allowed band
            for v in (0.95, 1.05):
                ax.axhline(v, color=AXIS, linewidth=0.8)
        for m in methods:
            d = steps[(steps["method"] == m) & (steps["seed"] == (0 if m == "rule" else seed))
                      & (steps["day"] == day)].sort_values("t")
            if d.empty:
                continue
            c = NEUTRAL if col == "price" else color(m)
            lw = 3.2 if (m == "rule" and col != "price") else 1.7   # rule wider underneath: overlaps stay visible
            if m == "rule" and col != "price":
                c = "#bdbdbd"                                    # light grey underlay, agents on top
            x = hours[:len(d)]
            if col == "volt":
                ax.step(x, d["v_max"].values, where="post", color=c, linewidth=lw, label=label(m))
                ax.step(x, d["v_min"].values, where="post", color=c, linewidth=lw)
            elif col == "caps":
                if cap_cols:
                    ax.step(x, d[cap_cols].sum(axis=1).values, where="post", color=c, linewidth=lw, label=label(m))
            elif col in d:
                ax.step(x, d[col].values, where="post", color=c, linewidth=lw, label=label(m))
            if col == "price":
                break                                            # same price for every method
        ax.set_ylabel(ttl)
        if col == "volt":
            ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.95, 1.0, 1.05]))
        else:
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=col in ("taps_0", "caps")))
        ax.grid(True, axis="y")
    handles, names = axes[2].get_legend_handles_labels()
    key = grid[3, 1]                                             # free slot -> legend
    key.axis("off")
    key.legend(handles, names, loc="center", frameon=False, fontsize=11.5, handlelength=3)
    for ax in (grid[3, 0], grid[2, 1]):
        ax.set_xlabel("Hour of day")
        ax.tick_params(labelbottom=True)
    grid[3, 0].set_xticks(range(0, 25, 4))
    fig.align_ylabels(grid[:, 0])
    fig.align_ylabels(grid[:3, 1])
    fig.tight_layout(h_pad=0.9, w_pad=2.5)
    print(f"  fig_example_day: {split} day {day}")
    save(fig, out_dir, "fig_example_day")


# Methods of the comparison figures: everything trained on the base setting, i.e. no
# '_w3-' / '_tsv-' variants (those have fig_tradeoff and the term-scale figure).
COMPARE_METHODS = ["dqn", "ppo_multi", "ppo_single", "ppo_noscale", "ppo_multi_loss",
                   "sac_multi", "sac_single", "sac_noscale", "sac_multi_loss"]
PART_COLORS = {"cost": "#4c6a92", "switch": "#c98a3c", "volt": "#8e6bb0"}   # muted, distinct from method hues


def fig_return_breakdown(summary, out_dir, feeder):
    """What each method's own Return is made of (Lu, 2026-12-07: no differences to rule-based).
    Return = -(W_COST * cost + P_SW * switches + P_V * viol_mag) has only negative terms, so the bars show
    -Return = cost + switching penalty + voltage penalty, all positive, stacked from 0
    ($/day, shorter = better); the total is written at the bar end, the error bar is the std
    of the Return over seeds.
    Example: rule-based 7875 + 845 + 211 = 8931 (Return -8931)"""
    s = summary.set_index("method")
    methods = [m for m in ["rule"] + COMPARE_METHODS if m in s.index]
    if not methods:
        return print("  fig_return_breakdown: no runs yet, skipped")
    parts = [("cost", "Cost", lambda x: W_COST * x["cost_usd_mean"]),
             ("switch", "Switching penalty", lambda x: P_SW * x["switch_ops_mean"]),
             ("volt", "Voltage penalty", lambda x: P_V * x["viol_mag_mean"])]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(methods) + 1.6))
    y = np.arange(len(methods))[::-1]
    for yi, m in zip(y, methods):
        x = s.loc[m]
        left = 0.0
        for key, name, f in parts:
            v = float(f(x))
            ax.barh(yi, v, left=left, height=0.56, color=PART_COLORS[key],
                    edgecolor="white", linewidth=1.2, label=name if yi == y[0] else None)
            left += v
        if x["return_usd_std"] > 0:
            ax.errorbar(left, yi, xerr=x["return_usd_std"], fmt="none", ecolor=TEXT, elinewidth=1.0, zorder=5)
        ax.annotate(f"{left:,.0f}", (left, yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.set_xlim(0, max(float(-s.loc[m, "return_usd_mean"]) for m in methods) * 1.1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_yticks(y)
    ax.set_yticklabels([label(m) for m in methods])
    ax.set_xlabel("\u2212Return = cost + penalties ($/day, lower = better)")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08 - 0.5 / len(methods)), ncol=3)
    fig.tight_layout()
    save(fig, out_dir, "fig_return_breakdown")


def fig_cost_violation(summary, out_dir, feeder):
    """Trade-off plane of all base-setting methods:
        x = voltage violation (pu/day), y = cost + switching penalty ($/day),
        all markers the same size (switching is already inside y).
    With switching folded into y, every point on a dashed line has the SAME Return
    (y + P_V * x = -Return), so the lines are exact iso-Return lines, labelled with the
    Return; down-left is better. All markers filled; rule-based a square.
    Example: rule (1.12 pu, 7875 + 844) on the -8931 line; ppo_multi (0.41, 8545 + 146)."""
    s = summary.set_index("method")
    methods = [m for m in ["rule"] + COMPARE_METHODS if m in s.index]
    if len(methods) < 2:
        return print("  fig_cost_violation: needs >= 2 methods, skipped")
    with plt.rc_context(BIG_FONT):
        _draw_cost_violation(s, methods, out_dir)


# 2026-12-09 (Lu): cost-violation plots with fonts 2x the paper style, bigger points, axis labels
# further from the tick labels, legend below in two rows (PPO first row, SAC second row);
# figure size chosen so the saved PNG keeps the old ~1.6 width : height.
BIG_FONT = {"font.size": 22, "axes.labelsize": 23, "xtick.labelsize": 21, "ytick.labelsize": 21,
            "legend.fontsize": 21, "xtick.major.size": 6, "ytick.major.size": 6,
            "axes.labelpad": 14, "xtick.major.pad": 6, "ytick.major.pad": 6}
BIG_FIGSIZE = (13.5, 10.5)
BIG_POINT = 230                        # scatter area (pt^2), ~ legend markersize 15
LEGEND_ROWS = [["rule", "ppo_multi", "ppo_single", "ppo_noscale", "ppo_multi_loss"],
               ["dqn", "sac_multi", "sac_single", "sac_noscale", "sac_multi_loss"]]


def legend_below(ax, methods):
    """Legend under the x-axis label: row 1 rule + PPO, row 2 DQN + SAC (a missing method
    leaves an empty slot, so the rows never shift). Keys filled, coloured by variant_color."""
    handles, labels = [], []
    for col in range(len(LEGEND_ROWS[0])):           # matplotlib fills a legend column by column
        for row in LEGEND_ROWS:
            m = row[col]
            if m in methods:
                handles.append(matplotlib.lines.Line2D(
                    [], [], linestyle="none", marker=marker(m), markersize=15,
                    markerfacecolor=variant_color(m), markeredgecolor="white", markeredgewidth=0.8))
                labels.append(label(m))
            else:
                handles.append(matplotlib.lines.Line2D([], [], linestyle="none"))
                labels.append("")
    below = ax.transAxes + matplotlib.transforms.ScaledTranslation(0, -1.0, ax.figure.dpi_scale_trans)
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), bbox_transform=below,
              ncol=len(LEGEND_ROWS[0]),
              handlelength=1.0, columnspacing=1.2, handletextpad=0.4, labelspacing=0.5)


def _draw_cost_violation(s, methods, out_dir):
    fig, ax = plt.subplots(figsize=BIG_FIGSIZE)
    xs, ys = [], []
    for m in methods:
        x = s.loc[m]
        xv, yv = x["viol_mag_mean"], W_COST * x["cost_usd_mean"] + P_SW * x["switch_ops_mean"]
        xs.append(xv)
        ys.append(yv)
        ax.errorbar(xv, yv, xerr=x["viol_mag_std"], yerr=x["cost_usd_std"], fmt="none",
                    ecolor=variant_color(m), elinewidth=0.8, capsize=0, zorder=2)
        ax.scatter(xv, yv, s=BIG_POINT, marker=marker(m),
                   facecolor=variant_color(m), edgecolor="white", linewidth=1.0, zorder=3, label=label(m))
    xlo, xhi = 0, max(xs) * 1.12
    ylo, yhi = min(ys) - 150, max(ys) + 150
    rets = np.arange(np.floor(-(max(ys) + P_V * max(xs)) / 250) * 250, -(min(ys)) + 1, 250)
    gx = np.array([xlo, xhi])
    for R in rets:
        gy = -R - P_V * gx
        ax.plot(gx, gy, color="#c8c8c8", linestyle=(0, (3, 2)), linewidth=0.6, zorder=1)
        xl = xhi * 0.01                                          # left edge: the points sit further right
        yl = -R - P_V * xl
        if ylo < yl < yhi - 40:
            ax.annotate(f"R = {R:,.0f}".replace("-", "\u2212"), (xl, yl), fontsize=19, color=TEXT2, ha="left", va="bottom")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("Voltage violation (pu/day)")
    ax.set_ylabel("Cost + switching penalty ($/day)")
    ax.grid(False)
    legend_below(ax, methods)
    fig.tight_layout()
    save(fig, out_dir, "fig_cost_violation")


def fig_daily_diff(daily, out_dir, feeder):
    """Paired per-day comparison with rule-based on the SAME days: for each method, the
    distribution over days of (method Return - rule Return) in $/day (seeds averaged per
    day first), as a box plot; the share of days on which the method is better is written
    at the right. Gives an uncertainty even with one seed.
    Example: ppo_single median +450 $/day, better on 94 % of the 173 test days"""
    rule = daily[daily["method"] == "rule"].groupby("day")["return_usd"].mean()
    if rule.empty:
        return print("  fig_daily_diff: no rule-based run, skipped")
    methods = [m for m in COMPARE_METHODS if m in set(daily["method"])]
    if not methods:
        return print("  fig_daily_diff: no learned run yet, skipped")
    diffs = [(daily[daily["method"] == m].groupby("day")["return_usd"].mean() - rule).dropna().values
             for m in methods]
    fig, ax = plt.subplots(figsize=(8.4, 0.55 * len(methods) + 1.4))
    y = np.arange(len(methods))[::-1]
    bp = ax.boxplot(diffs, positions=y, orientation="horizontal", widths=0.55, patch_artist=True,
                    showfliers=True,
                    flierprops=dict(marker="o", markersize=5.5, markerfacecolor=TEXT2,
                                    markeredgecolor="white", markeredgewidth=0.6, alpha=0.75),
                    whiskerprops=dict(color=TEXT2, linewidth=1.6),
                    capprops=dict(color=TEXT2, linewidth=1.6),
                    medianprops=dict(color=TEXT, linewidth=2.6, solid_capstyle="butt"))
    for patch, m in zip(bp["boxes"], methods):
        rgb = matplotlib.colors.to_rgb(color(m))
        patch.set_facecolor((*rgb, 0.0 if m.endswith("_loss") else 0.35))
        patch.set_edgecolor(color(m))
        patch.set_linewidth(2.0)
    ax.axvline(0, color=TEXT2, linewidth=0.7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for yi, d in zip(y, diffs):
        ax.annotate(f"{100 * np.mean(d > 0):.0f}%", (1.01, yi), xycoords=("axes fraction", "data"),
                    va="center", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.annotate("days\nbetter", (1.01, 1.0), xycoords="axes fraction", va="bottom", fontsize=9.5, color=TEXT2)
    ax.set_yticks(y)
    ax.set_yticklabels([label(m) for m in methods])
    ax.set_xlabel(f"Daily Return minus rule-based ($/day, positive = better), {len(rule)} days")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    fig.tight_layout()
    save(fig, out_dir, "fig_daily_diff")


# =============================================================================
# 6. MAIN
# =============================================================================
def make_all(results_root: Path, feeder: str, out_dir: Path = None, day=None, split: str = "test"):
    """Tables and figures of one results root, written to figures_root(results_root)/<feeder>/.
    split "val" reads val_steps.csv and writes to .../<feeder>_val/ (test outputs untouched)."""
    style()
    steps = load_steps(results_root, feeder, split)
    if steps.empty:
        return print(f"no {split}_steps.csv found under {Path(results_root) / str(feeder)}")
    sub = str(feeder) if split == "test" else f"{feeder}_{split}"
    out_dir = Path(out_dir or figures_root(results_root) / sub)
    out_dir.mkdir(parents=True, exist_ok=True)
    daily = daily_metrics(steps)
    summary = summarize(daily)
    daily.to_csv(out_dir / "daily_metrics.csv", index=False)
    print(f"feeder {feeder}: {steps['method'].nunique()} methods, {len(steps)} {split} steps")
    write_table(summary, out_dir, feeder, split)
    table_main(summary, out_dir, feeder, split)
    table_critic_ablation(summary, out_dir, feeder, split)
    table_loss_ablation(summary, out_dir, feeder, split)
    fig_tradeoff(summary, out_dir, feeder)
    fig_return_breakdown(summary, out_dir, feeder)
    fig_cost_violation(summary, out_dir, feeder)
    fig_daily_diff(daily, out_dir, feeder)
    fig_example_day(steps, summary, out_dir, feeder, day=day, split=split)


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
    ap.add_argument("--day", type=int, default=None, help="day for fig_example_day")
    ap.add_argument("--split", choices=("test", "val"), default="test",
                    help="val: read val_steps.csv (evaluate.py --split val), write .../<feeder>_val/")
    ap.add_argument("--demo", action="store_true", help="make fake results and draw them")
    args = ap.parse_args()
    if args.demo:
        demo_root = ROOT / "results_demo"
        make_demo_results(demo_root)
        make_all(demo_root, "13")
    else:
        make_all(Path(args.results), args.feeder, day=args.day, split=args.split)
