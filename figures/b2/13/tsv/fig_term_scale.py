"""Group 4 of experiment_plan.md (term-scale invariance): cost / switching vs voltage violation,
arrows from the f = 1 run to its _tsv-0.25 and _tsv-4 runs. Mean over seeds, thin bars = seed std.
Rows PPO / SAC, columns cost / switching, x = violation (pu/day, log). Style, colours, markers and
line styles from plots/test_figures.py (not changed).
Markers: f = 1 large filled (start of both arrows), f = 0.25 hollow, f = 4 small filled.
A multi method should barely move; single / no-scale move like a weight change.
Rule-based is left out (it is far below in cost and only stretches the axes).
Usage (from the project root): python figures/b2/13/tsv/fig_term_scale.py [test|val]
  -> figures/b2/13/tsv/fig_term_scale[_val].png"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from plots.test_figures import LABELS, color, marker, linestyle, style, save

split = sys.argv[1] if len(sys.argv) > 1 else "test"
src = ROOT / "figures/b2/13" if split == "test" else ROOT / "figures/b2/13_val"
out = Path(__file__).resolve().parent
d = pd.read_csv(src / "daily_metrics.csv")
per_seed = d.groupby(["method", "seed"])[["cost_usd", "switch_ops", "viol_mag"]].mean()
mean = per_seed.groupby("method").mean()
std = per_seed.groupby("method").std(ddof=1).fillna(0.0)

GREY = "#5c5c5c"
style()
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True)
panels = [("cost_usd", "Cost ($/day)"), ("switch_ops", "Switching (ops/day)")]
for row, algo in enumerate(("ppo", "sac")):
    for col, (y, ylabel) in enumerate(panels):
        ax = axes[row, col]
        for crit in ("multi", "single", "noscale"):
            base = f"{algo}_{crit}"
            c, mk = color(base), marker(base)
            pts = {1.0: base, 0.25: f"{base}_tsv-0.25", 4.0: f"{base}_tsv-4"}
            if any(m not in mean.index for m in pts.values()):
                continue
            xy = {f: (mean.loc[m, "viol_mag"], mean.loc[m, y]) for f, m in pts.items()}
            for f, m in pts.items():
                ax.errorbar(*xy[f], xerr=std.loc[m, "viol_mag"], yerr=std.loc[m, y], color=c,
                            elinewidth=0.6, alpha=0.4, linestyle="none")
            for f in (0.25, 4.0):
                ax.annotate("", xy=xy[f], xytext=xy[1.0],
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=5, shrinkB=5,
                                            linestyle=linestyle(base), mutation_scale=11))
            ax.plot(*xy[0.25], marker=mk, markersize=6.5, linestyle="none", color=c,
                    markeredgecolor=c, markeredgewidth=1.3, markerfacecolor="white")
            ax.plot(*xy[4.0], marker=mk, markersize=5, linestyle="none", color=c, markeredgecolor=c)
            ax.plot(*xy[1.0], marker=mk, markersize=8.5, linestyle="none", color=c,
                    markeredgecolor="white", markeredgewidth=1.0, zorder=5)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 4]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(True, axis="both", which="major")
        ax.set_ylabel(ylabel)
        if row == 1:
            ax.set_xlabel("Voltage violation (pu/day, log scale)")
    axes[row, 0].set_title(algo.upper(), loc="left")

handles = [Line2D([], [], color=color(m), marker=marker(m), linestyle=linestyle(m), markersize=6,
                  markeredgecolor="white", label=LABELS[m])
           for m in ("ppo_multi", "ppo_single", "ppo_noscale", "sac_multi", "sac_single", "sac_noscale")]
handles += [Line2D([], [], color=GREY, marker="o", linestyle="none", markersize=8.5,
                   markeredgecolor="white", label="f = 1 (arrow start)"),
            Line2D([], [], color=GREY, marker="o", linestyle="none", markersize=6.5,
                   markerfacecolor="white", markeredgewidth=1.3, label="f = 0.25 (volt term ×0.25)"),
            Line2D([], [], color=GREY, marker="o", linestyle="none", markersize=5,
                   label="f = 4 (volt term ×4)")]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
save(fig, out, "fig_term_scale" + ("" if split == "test" else "_val"))
