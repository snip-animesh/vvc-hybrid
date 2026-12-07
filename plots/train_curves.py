"""
plots/train_curves.py — learning curves of the TRAINING runs (Lu)
==================================================================
Input  (written by train.py, one folder per run):
    results/<feeder>/<method>/seed<k>/train_log.csv   one row per training day (episode)
    results/<feeder>/<method>/seed<k>/eval_log.csv    one row per evaluation on test days
Output:
    figures/<feeder>/fig_learning_curves.png / .pdf    DQN vs PPO vs SAC
    figures/<feeder>/fig_ablation_curves.png / .pdf    multi vs single vs no-scale
    (figures/ sits next to results/; a tag gets figures/<tag>/, see test_figures.figures_root)

Usage (from the vvc-hybrid folder):
    python -m plots.train_curves --feeder 13
    python -m plots.train_curves --feeder 13 --smooth 50     # smoother training curves
    python -m plots.train_curves --demo                      # check this file now

The ROW FORMAT of both logs is defined HERE, by episode_row() and eval_row(),
and train.py calls these same functions, so writer and reader never disagree:

  train_log.csv  (columns = common.spec.TRAIN_LOG_COLUMNS)
    env_step   environment steps done so far (at the end of this day)
    episode    episode number, from 1
    day        data day of this episode
    return     sum of r over the 48 steps
    cost_usd   money of the day (sum of info["cost_usd"])
    n_switch   tap + capacitor operations of the day
    n_viol     steps of the day (0..48) with at least one node outside 1 +/- 0.05 pu
    viol_mag   sum of info["viol_mag"] over the day (pu)
  Example row:  4800, 100, 251, -183.4, 6120.5, 14, 3, 0.042

  eval_log.csv   (columns = common.spec.EVAL_LOG_COLUMNS), mean over the eval days
    env_step, test_cost_per_day, test_viol_freq (% of steps), test_viol_mag (pu/day),
    test_switch_per_day
  Example row:  10000, 5402.1, 6.3, 0.051, 12.4
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from common.spec import TRAIN_LOG_COLUMNS, EVAL_LOG_COLUMNS
from plots.test_figures import (COLORS, LABELS, MAIN_METHODS, ABLATION_METHODS, TEXT, TEXT2,
                                color, style, save, figures_root)

ROOT = Path(__file__).resolve().parents[1]
LEARNED_MAIN = [m for m in MAIN_METHODS if m != "rule"]          # dqn, ppo_multi, sac_multi


# =============================================================================
# 1. LOG ROWS (used by train.py)
# =============================================================================
def episode_row(infos: list, env_step: int, episode: int) -> dict:
    """The 48 info dicts of one training day -> one train_log.csv row.
    Example:
        infos = [info_t0, ..., info_t47]   (from env.step)
        episode_row(infos, env_step=4800, episode=100)
        -> {"env_step": 4800, "episode": 100, "day": 251, "return": -183.4,
            "cost_usd": 6120.5, "n_switch": 14, "n_viol": 3, "viol_mag": 0.042}"""
    row = {
        "env_step": int(env_step),
        "episode": int(episode),
        "day": int(infos[0]["day"]),
        "return": float(sum(float(np.sum(i["r_vec"])) for i in infos)),
        "cost_usd": float(sum(i["cost_usd"] for i in infos)),
        "n_switch": int(sum(i["n_switch"] for i in infos)),
        "n_viol": int(sum(i["n_viol"] > 0 for i in infos)),
        "viol_mag": float(np.nansum([i["viol_mag"] for i in infos])),
    }
    assert tuple(row) == TRAIN_LOG_COLUMNS
    return row


def eval_row(day_infos: list, env_step: int) -> dict:
    """Infos of several evaluation days (a list of lists of 48 dicts) -> one
    eval_log.csv row, averaged over the days.
    Example: 30 test days at env_step 10000
        -> {"env_step": 10000, "test_cost_per_day": 5402.1, "test_viol_freq": 6.3,
            "test_viol_mag": 0.051, "test_switch_per_day": 12.4}"""
    steps = [i for day in day_infos for i in day]
    row = {
        "env_step": int(env_step),
        "test_cost_per_day": float(np.mean([sum(i["cost_usd"] for i in d) for d in day_infos])),
        "test_viol_freq": 100.0 * float(np.mean([i["n_viol"] > 0 for i in steps])),
        "test_viol_mag": float(np.mean([np.nansum([i["viol_mag"] for i in d]) for d in day_infos])),
        "test_switch_per_day": float(np.mean([sum(i["n_switch"] for i in d) for d in day_infos])),
    }
    assert tuple(row) == EVAL_LOG_COLUMNS
    return row


def run_eval(agent, env, days, env_step: int, with_infos: bool = False):
    """Run the agent deterministically on the given days and return eval_row().
    with_infos=True -> (eval_row, day_infos), day_infos = list of days, each 48 info dicts
    (train.py uses them for the loss-only val score of _loss runs).
    Example (in train.py, every eval_every steps):
        eval_rows.append(run_eval(agent, eval_env, eval_days, step))"""
    day_infos = []
    for d in days:
        obs, _ = env.reset(options={"day": int(d)})
        infos = []
        while True:
            obs, r, term, trunc, info = env.step(agent.act(obs, deterministic=True))
            infos.append(info)
            if term or trunc:
                break
        day_infos.append(infos)
    row = eval_row(day_infos, env_step)
    return (row, day_infos) if with_infos else row


# =============================================================================
# 2. READING THE LOGS
# =============================================================================
def load_logs(results_root: Path, feeder: str, name: str) -> pd.DataFrame:
    """All train_log.csv (name="train_log") or eval_log.csv files of one feeder.
    Example: results/13/sac_multi/seed0/train_log.csv ... -> one DataFrame with
    the extra columns method and seed"""
    frames = []
    for csv in sorted((Path(results_root) / str(feeder)).glob(f"*/seed*/{name}.csv")):
        df = pd.read_csv(csv)
        df["method"] = csv.parent.parent.name
        df["seed"] = int(csv.parent.name.replace("seed", ""))
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def curve(df: pd.DataFrame, method: str, col: str, smooth: int = 1, n_points: int = 200):
    """Mean and std over seeds of one column against env steps.
    Each seed is smoothed (rolling mean over `smooth` rows), then put on a common
    grid of env steps (up to the shortest run) so seeds can be averaged.
    Example: curve(train, "sac_multi", "return", smooth=20)
             -> grid (200,), mean (200,), std (200,), n_seeds 5"""
    d = df[df["method"] == method]
    if d.empty:
        return None
    seeds = [g.sort_values("env_step") for _, g in d.groupby("seed")]
    end = min(g["env_step"].max() for g in seeds)
    start = max(g["env_step"].min() for g in seeds)
    if end <= start:
        return None
    grid = np.linspace(start, end, n_points)
    ys = []
    for g in seeds:
        y = g[col].rolling(max(1, smooth), min_periods=1).mean().to_numpy()
        ys.append(np.interp(grid, g["env_step"].to_numpy(), y))
    ys = np.array(ys)
    return grid, ys.mean(axis=0), ys.std(axis=0), len(seeds)


# =============================================================================
# 3. DRAWING
# =============================================================================
def _end_labels(ax, ends):
    """Direct labels at the right end of each line, pushed apart so they never
    overlap. ends = [(y_end, text, colour), ...]. Used only for <= 4 lines."""
    if not ends or len(ends) > 4:
        return
    lo, hi = ax.get_ylim()
    span = hi - lo
    ends = sorted(ends, key=lambda e: e[0])
    placed = []
    for y, text, c in ends:
        y = max(y, placed[-1] + 0.09 * span) if placed else y
        placed.append(y)
        ax.plot([1.01], [(y - lo) / span], marker="s", markersize=4, color=c,
                transform=ax.transAxes, clip_on=False)
        ax.annotate(text, (1.03, (y - lo) / span), xycoords="axes fraction",
                    fontsize=7, color=TEXT, va="center")


def draw_panel(ax, df, methods, col, title, smooth=1, reference=None):
    """One panel: one line (+ shaded std over seeds) per method; optional dashed
    reference line (e.g. the rule-based value). Returns True if anything was drawn."""
    ends, drawn = [], False
    for m in methods:
        c = curve(df, m, col, smooth=smooth)
        if c is None:
            continue
        x, mean, std, n = c
        ax.fill_between(x, mean - std, mean + std, color=color(m), alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=color(m), label=f"{LABELS.get(m, m)} ({n} seeds)")
        ends.append((mean[-1], LABELS.get(m, m), color(m)))
        drawn = True
    if reference is not None and drawn:
        ax.axhline(reference, color=COLORS["rule"], linestyle="--", linewidth=1.2,
                   label=LABELS["rule"])
    ax.set_title(title, loc="left", color=TEXT, fontsize=9)
    ax.grid(True, axis="both")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1000:g}k" if v else "0"))            # 20000 -> "20k"
    _end_labels(ax, ends)
    return drawn


def figure(train, evals, methods, feeder, name, title, smooth, out_dir):
    """2 x 2 small multiples (each panel has its own y-axis):
        training return per day        | training violation steps per day
        test cost per day (eval)       | test violation steps % (eval)
    Example: methods [dqn, ppo_multi, sac_multi] -> fig_learning_curves.png"""
    rule_eval = evals[evals["method"] == "rule"] if not evals.empty else evals
    ref_cost = rule_eval["test_cost_per_day"].mean() if len(rule_eval) else None
    ref_viol = rule_eval["test_viol_freq"].mean() if len(rule_eval) else None
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.8), sharex=True)
    ok = [
        draw_panel(axes[0, 0], train, methods, "return", f"Training return (per day, smoothed {smooth})", smooth),
        draw_panel(axes[0, 1], train, methods, "n_viol", "Training violation steps (per day)", smooth),
        draw_panel(axes[1, 0], evals, methods, "test_cost_per_day", "Test cost ($/day)", 1, ref_cost),
        draw_panel(axes[1, 1], evals, methods, "test_viol_freq", "Test violation steps (%)", 1, ref_viol),
    ]
    if not any(ok):
        plt.close(fig)
        return print(f"  {name}: no logs for {methods}, skipped")
    for ax in axes[1]:
        ax.set_xlabel("Environment steps")
    handles, labels = [], []
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 0.93, 0.97))
    save(fig, out_dir, name)


def make_all(results_root: Path, feeder: str, smooth: int = 20, out_dir: Path = None):
    style()
    train = load_logs(results_root, feeder, "train_log")
    evals = load_logs(results_root, feeder, "eval_log")
    if train.empty and evals.empty:
        return print(f"no train_log.csv / eval_log.csv under {Path(results_root) / str(feeder)}")
    out_dir = Path(out_dir or figures_root(results_root) / str(feeder))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"feeder {feeder}: train logs of {sorted(train['method'].unique()) if len(train) else []}")
    figure(train, evals, LEARNED_MAIN, feeder, "fig_learning_curves",
           f"Learning curves, IEEE {feeder}-bus (mean ± std over seeds)", smooth, out_dir)
    figure(train, evals, ABLATION_METHODS, feeder, "fig_ablation_curves",
           f"Critic ablation, IEEE {feeder}-bus", smooth, out_dir)


# =============================================================================
# 4. DEMO: python -m plots.train_curves --demo
# =============================================================================
def make_demo_logs(root: Path, seeds=(0, 1, 2)) -> None:
    """Writes logs to results_demo/13/... to check this file:
      * dqn: a REAL short run of the DQN on the mock env, logged with
        episode_row() / run_eval() exactly as train.py will do;
      * the other methods: made-up curves (numbers mean nothing).
    """
    from envs.mock_env import MockVVCEnv
    from envs.vvc_der_env import load_config
    from agents.dqn_multihead import MultiHeadDQN

    cfg = load_config()
    cfg.update(method="dqn")
    cfg["train"]["device"] = "cpu"
    cfg["dqn"].update(eps_decay_steps=1500, target_copy_steps=200)
    for seed in seeds:                                            # real DQN on the mock env
        env, eval_env = MockVVCEnv("13", "train"), MockVVCEnv("13", "test")
        agent = MultiHeadDQN(env.vvc_spec, cfg, seed)
        train_rows, eval_rows, infos, episode = [], [], [], 0
        obs, _ = env.reset(seed=seed)
        for step in range(1, 4001):
            a = agent.act(obs)
            nxt, r, term, trunc, info = env.step(a)
            agent.observe(obs, a, r, info["r_vec"], nxt, term, trunc, info)
            infos.append(info)
            if agent.ready():
                agent.update()
            if term or trunc:
                episode += 1
                train_rows.append(episode_row(infos, step, episode))
                infos = []
                obs, _ = env.reset()
            else:
                obs = nxt
            if step % 500 == 0:
                eval_rows.append(run_eval(agent, eval_env, [403, 450, 500], step))
        d = root / "13" / "dqn" / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(train_rows).to_csv(d / "train_log.csv", index=False)
        pd.DataFrame(eval_rows).to_csv(d / "eval_log.csv", index=False)

    rng = np.random.default_rng(0)                                # made-up curves
    fake = {"ppo_multi": 0.6, "sac_multi": 1.4, "ppo_single": 0.4, "sac_single": 1.0,
            "ppo_noscale": 0.5, "sac_noscale": 1.2}
    for method, speed in fake.items():
        for seed in seeds:
            steps = np.arange(48, 4001, 48)
            prog = 1 - np.exp(-speed * steps / 1500)
            ret = -95 + 94 * prog + rng.normal(0, 4, len(steps))
            nv = np.clip(30 * (1 - prog) + rng.normal(0, 2, len(steps)), 0, 48)
            tr = pd.DataFrame({"env_step": steps, "episode": np.arange(1, len(steps) + 1),
                               "day": rng.integers(0, 403, len(steps)), "return": ret,
                               "cost_usd": 6000 - 800 * prog, "n_switch": 40 * (1 - prog),
                               "n_viol": nv.round(), "viol_mag": 0.05 * nv})
            es = np.arange(500, 4001, 500)
            pe = 1 - np.exp(-speed * es / 1500)
            ev = pd.DataFrame({"env_step": es, "test_cost_per_day": 6000 - 800 * pe + rng.normal(0, 20, len(es)),
                               "test_viol_freq": 60 * (1 - pe), "test_viol_mag": 0.1 * (1 - pe),
                               "test_switch_per_day": 40 * (1 - pe)})
            d = root / "13" / method / f"seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            tr.to_csv(d / "train_log.csv", index=False)
            ev.to_csv(d / "eval_log.csv", index=False)
    d = root / "13" / "rule" / "seed0"                            # rule-based: one evaluation
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"env_step": 0, "test_cost_per_day": 5600.0, "test_viol_freq": 8.0,
                   "test_viol_mag": 0.02, "test_switch_per_day": 10.0}]).to_csv(d / "eval_log.csv", index=False)
    print(f"demo logs written to {root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeder", default="13")
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--smooth", type=int, default=20, help="rolling mean over this many episodes")
    ap.add_argument("--demo", action="store_true", help="make demo logs and draw them")
    args = ap.parse_args()
    if args.demo:
        demo_root = ROOT / "results_demo"
        make_demo_logs(demo_root)
        make_all(demo_root, "13", smooth=5)
    else:
        make_all(Path(args.results), args.feeder, smooth=args.smooth)
