"""123-bus test trade-off for the report: same plane as fig_cost_violation in plots/test_figures.py
(x = voltage violation, y = cost + switching penalty, dashed = iso-Return lines, all markers the same size,
all markers filled), but with a LOG x axis because the rule (~65 pu/day) sits far right of the RL agents
(~1.5-12 pu/day), fewer iso-Return lines (every 2000 $/day) labelled at the right edge. plots/test_figures.py is not changed.
Usage (from the project root): python figures/b2/123/fig_cost_violation_log.py [test|val]
  -> figures/b2/123/fig_cost_violation_log[_val].png"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from plots.test_figures import (W_COST, P_SW, P_V, COMPARE_METHODS, TEXT2, label, marker,
                                save, style, summarize, variant_color,
                                BIG_FONT, BIG_FIGSIZE, BIG_POINT, legend_below)

split = sys.argv[1] if len(sys.argv) > 1 else "test"
src = ROOT / ("figures/b2/123" if split == "test" else "figures/b2/123_val")
out = Path(__file__).resolve().parent
s = summarize(pd.read_csv(src / "daily_metrics.csv")).set_index("method")
methods = [m for m in ["rule"] + COMPARE_METHODS if m in s.index]

style()
plt.rcParams.update(BIG_FONT)                                   # fonts 2x, legend below (Lu, 2026-12-09)
fig, ax = plt.subplots(figsize=BIG_FIGSIZE)
xs, ys = [], []
for m in methods:
    r = s.loc[m]
    xv, yv = r["viol_mag_mean"], W_COST * r["cost_usd_mean"] + P_SW * r["switch_ops_mean"]
    xs.append(xv)
    ys.append(yv)
    ax.errorbar(xv, yv, xerr=r["viol_mag_std"], yerr=r["cost_usd_std"], fmt="none",
                ecolor=variant_color(m), elinewidth=0.8, capsize=0, zorder=2)
    ax.scatter(xv, yv, s=BIG_POINT, marker=marker(m),
               facecolor=variant_color(m), edgecolor="white", linewidth=1.0, zorder=3)

xlo, xhi = min(xs) / 1.6, max(xs) * 1.6
ylo, yhi = min(ys) - 600, max(ys) + 600
gx = np.geomspace(xlo, xhi, 200)
step = 2000
last_top = -np.inf
for R in np.arange(np.floor(-(yhi + P_V * xhi) / step) * step, -ylo + 1, step)[::-1]:   # left to right
    gy = -R - P_V * gx
    ax.plot(gx, gy, color="#c8c8c8", linestyle=(0, (3, 2)), linewidth=0.6, zorder=1)
    xl = xlo * 1.05                                              # left edge, above the line
    yl = -R - P_V * xl
    txt = f"{R:,.0f}".replace("-", "−")
    if ylo + 100 < yl < yhi - 250:
        ax.annotate("R = " + txt, (xl, yl), fontsize=18, color=TEXT2, ha="left", va="bottom")
    elif (R / step) % 2 == 0:                                    # steep lines on the right: label every
        xt = (-R - yhi) / P_V                                     # other one where it leaves the top
        if xl < xt < xhi / 1.15 and np.log10(xt) - last_top > 0.15:   # no overlapping labels
            last_top = np.log10(xt)
            ax.annotate(txt, (xt, yhi), xytext=(0, 3), textcoords="offset points", fontsize=16,
                        color=TEXT2, ha="center", va="bottom", annotation_clip=False)
ax.set_xscale("log")
ticks = [t for t in (1, 2, 5, 10, 20, 50, 100) if xlo <= t <= xhi]
ax.xaxis.set_major_locator(FixedLocator(ticks))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlim(xlo, xhi)
ax.set_ylim(ylo, yhi)
ax.set_xlabel("Voltage violation (pu/day, log scale)")
ax.set_ylabel("Cost + switching penalty ($/day)")
ax.grid(False)
legend_below(ax, methods)
fig.tight_layout()
save(fig, out, "fig_cost_violation_log" + ("" if split == "test" else "_val"))
