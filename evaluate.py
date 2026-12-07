"""
evaluate.py — final test of trained runs on ALL test days (Lu)
==============================================================
Usage (from the vvc-hybrid folder, conda activate vvc-rl):

    python evaluate.py --method sac_multi --feeder 13                 # every seed folder found
    python evaluate.py --method sac_multi ppo_multi dqn rule --feeder 13 --jobs 4
    python evaluate.py --all --feeder 13 --jobs 8                     # every method in results/13/
    python evaluate.py --method sac_multi --seeds 0 --days 5          # quick check on 5 test days
    python evaluate.py --all --tag pilot                              # runs trained with --tag pilot
    python evaluate.py --all --mock                                   # runs trained with --mock
    python evaluate.py --all --tag pilot2 --split val                 # on the 68 VAL days instead

For each run folder  results/<feeder>/<method>/seed<k>/  (made by train.py) it
    1. reads config.json (the exact config the run was trained with),
    2. builds the agent with make_agent and loads model_best.pt (best val score during
       training; --model final -> model.pt, the end of training; rule: nothing to load),
    3. runs it deterministically on every test day (env split "test"), and writes
         test_steps.csv      one row per test step, row format = plots.test_figures.info_to_row
         test.log            the progress lines of this test, each line with its time (+ traceback)
         test_summary.json   the eval_log.csv metrics (plots.train_curves.eval_row) over
                             all test days + method, seed, feeder, n_days, model file time
(common/spec.py section 11), and one log of the whole command:
    logs/<feeder>/test_<methods or all>_f<feeder>.log     (logs/<tag>/<feeder>/... for a tag)
Then draw the tables and figures with
    python -m plots.test_figures --feeder 13          (--results results/pilot for a tag)

--tag / --mock select the same folders as in train.py (results/<tag>/, results/mock/).
A run without the model file (training not finished) is skipped with a message.
Testing a run again always REPLACES its old test_steps.csv, test_summary.json and test.log.

--split val runs the same test on the 68 validation days (env split "val") instead, e.g. to
look at pilot runs without touching the test days. Its files get the prefix "val_" instead of
"test_" (val_steps.csv, val_summary.json, val.log; the summary has "split": "val"), so test
results are never overwritten. Draw them with  python -m plots.test_figures --split val ...
The metric names inside the summary stay test_cost_per_day etc. (same as eval_log.csv).
OpenDSS has ONE engine per process, so --jobs runs folders in separate processes.
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common.spec import run_dir
from common.agent_api import NonLearningAgent
from envs import make_env_for_method
from envs.vvc_der_env import load_config
from agents import make_agent
from plots.test_figures import info_to_row
from plots.train_curves import eval_row
from train import RunLog, now, resolve_tag, tagged_root, log_dir

ROOT = Path(__file__).resolve().parent

# keys train.py adds to config.json on top of the config itself
_RUN_KEYS = ("feeder", "seed", "tag", "mock", "device_used", "eval_split", "eval_day_list", "started")


def run_config(out: Path, fallback_cfg: dict) -> tuple:
    """(cfg, mock) of a run: its config.json if it exists, else the given config.
    The extra keys train.py wrote are removed again so make_agent sees a plain config."""
    path = out / "config.json"
    if not path.exists():
        return fallback_cfg, False
    with open(path) as f:
        saved = json.load(f)
    mock = bool(saved.get("mock", False))
    return {k: v for k, v in saved.items() if k not in _RUN_KEYS}, mock


def run_test_days(agent, env, days, method: str, seed: int) -> tuple:
    """Run the agent deterministically on each day.
    Returns (rows for test_steps.csv, infos per day for eval_row)."""
    rows, day_infos = [], []
    for d in days:
        obs, _ = env.reset(options={"day": int(d)})
        infos = []
        while True:
            obs, r, term, trunc, info = env.step(agent.act(obs, deterministic=True))
            infos.append(info)
            rows.append(info_to_row(info, method, seed))
            if term or trunc:
                break
        day_infos.append(infos)
    return rows, day_infos


SPLITS = ("test", "val")


def evaluate_one(method: str, feeder: str, seed: int, results_root: str, base_cfg: dict,
                 n_days: int = None, device: str = None, mock: bool = None,
                 which: str = "best", split: str = "test") -> str:
    """Test one run folder on the days of `split` (its old <split>_* files are deleted first).
    Returns a one-line message."""
    assert split in SPLITS, f"split must be one of {SPLITS}, got '{split}'"
    out = Path(run_dir(results_root, feeder, method, seed))
    tag = f"[{method} f{feeder} s{seed}]"
    for name in (f"{split}_steps.csv", f"{split}_summary.json"):   # never keep results of an old model
        (out / name).unlink(missing_ok=True)

    with RunLog(out / f"{split}.log", f"{tag} ") as log:
        return _evaluate(method, feeder, seed, out, base_cfg, n_days, device, mock, log, which, split)


MODEL_FILES = {"best": "model_best.pt", "final": "model.pt"}


def _evaluate(method, feeder, seed, out: Path, base_cfg, n_days, device, mock, log,
              which: str = "best", split: str = "test") -> str:
    tag = f"[{method} f{feeder} s{seed}]"
    cfg, saved_mock = run_config(out, base_cfg)
    cfg["env"]["feeder"] = str(feeder)
    if device is not None:
        cfg["train"]["device"] = device
    use_mock = saved_mock if mock is None else mock

    env = make_env_for_method(method, feeder, split, cfg, mock=use_mock)
    agent = make_agent(method, env.vvc_spec, cfg, seed)
    model = out / MODEL_FILES[which]
    if not isinstance(agent, NonLearningAgent):
        if not model.exists():
            msg = f"skipped: no {model.name} in {out} (training not finished?)"
            log(msg, echo=False)
            return f"{tag} {msg}"
        agent.load(str(model))

    days = np.asarray(env.days)
    if n_days is not None and n_days < len(days):
        days = days[np.linspace(0, len(days) - 1, n_days).round().astype(int)]

    log(f"start: agent {type(agent).__name__} on {agent.device}, mock={use_mock}, "
        f"model {model if model.exists() else 'none'}, {len(days)} {split} days "
        f"({days[0]}..{days[-1]}{'' if len(days) == days[-1] - days[0] + 1 else ', evenly spaced'})")
    t0 = time.time()
    rows, day_infos = run_test_days(agent, env, days, method, seed)
    pd.DataFrame(rows).to_csv(out / f"{split}_steps.csv", index=False)

    summary = eval_row(day_infos, env_step=-1)
    summary.pop("env_step")
    summary.update({
        "method": method, "seed": int(seed), "feeder": str(feeder), "mock": bool(use_mock),
        "split": split, "n_days": int(len(days)), "first_day": int(days[0]), "last_day": int(days[-1]),
        "test_return_per_day": float(np.mean([sum(float(np.sum(i["r_vec"])) for i in d)
                                              for d in day_infos])),
        "model": which if model.exists() else None,
        "model_file": str(model) if model.exists() else None,
        "model_time": (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(model.stat().st_mtime))
                       if model.exists() else None),
        "evaluated": now(),
    })
    with open(out / f"{split}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    msg = (f"{len(days)} {split} days: cost {summary['test_cost_per_day']:.1f} $/day, "
           f"viol {summary['test_viol_freq']:.1f}%, switch {summary['test_switch_per_day']:.1f}/day "
           f"({time.time() - t0:.0f} s) -> {split}_steps.csv, {split}_summary.json")
    log(msg, echo=False)
    return f"{tag} {msg}"


def _job(args):
    """Wrapper for the process pool."""
    try:
        return evaluate_one(*args)
    except Exception as e:                       # one broken run must not stop the others
        method, feeder, seed = args[:3]
        return f"[{method} f{feeder} s{seed}] FAILED (traceback in its test.log): {type(e).__name__}: {e}"


def find_runs(results_root: str, feeder: str, methods, seeds) -> list:
    """(method, seed) pairs that have a run folder. methods=None -> every method folder."""
    base = Path(results_root) / str(feeder)
    if methods is None:
        methods = sorted(p.name for p in base.glob("*") if p.is_dir() and p.name != "figures")
    runs = []
    for m in methods:
        found = sorted(int(p.name[4:]) for p in (base / m).glob("seed*") if p.name[4:].isdigit())
        if seeds is not None:
            missing = [s for s in seeds if s not in found]
            if missing and m != "rule":
                print(f"{now()} [{m}] no run folder for seeds {missing}")
            found = [s for s in found if s in seeds]
        if not found and m.startswith("rule") and (seeds is None or 0 in seeds):
            found = [0]                          # rule needs no training: test it directly
        if not found:
            print(f"{now()} [{m}] no run folders under {base / m}")
        runs += [(m, s) for s in found]
    return runs


def main():
    ap = argparse.ArgumentParser(description="Test trained runs on all test days.")
    ap.add_argument("--method", nargs="+", default=None, help="e.g. sac_multi ppo_multi dqn rule")
    ap.add_argument("--all", action="store_true", help="every method folder under results/<feeder>/")
    ap.add_argument("--feeder", default=None, help='"13" or "123" (default: env.feeder in the config)')
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed folder found")
    ap.add_argument("--jobs", type=int, default=1, help="run folders tested in parallel processes")
    ap.add_argument("--config", default="configs/base.yaml", help="used only if a run has no config.json")
    ap.add_argument("--results", default="results", help="results root folder")
    ap.add_argument("--days", type=int, default=None, help="only n evenly spaced days (quick check)")
    ap.add_argument("--split", choices=SPLITS, default="test",
                    help="test = the 173 test days (default); val = the 68 validation days, "
                         "files val_steps.csv / val_summary.json / val.log")
    ap.add_argument("--device", default="cpu", help="device for the networks (default cpu)")
    ap.add_argument("--mock", action="store_true", help="runs trained with --mock (results/mock/)")
    ap.add_argument("--tag", default=None, help="runs trained with --tag, e.g. pilot (results/pilot/)")
    ap.add_argument("--model", choices=sorted(MODEL_FILES), default="best",
                    help="best = model_best.pt (best val score, default), final = model.pt")
    args = ap.parse_args()
    if not args.all and not args.method:
        ap.error("give --method ... or --all")
    try:
        tag = resolve_tag(args.tag, args.mock)
    except ValueError as e:
        ap.error(str(e))

    base_cfg = load_config(args.config)
    feeder = str(args.feeder or base_cfg["env"]["feeder"])
    root = tagged_root(args.results, tag)
    runs = find_runs(root, feeder, None if args.all else args.method, args.seeds)
    if not runs:
        return print(f"{now()} nothing to evaluate under {Path(root) / feeder}")
    jobs = [(m, feeder, s, root, base_cfg, args.days, args.device, True if args.mock else None,
             args.model, args.split)
            for m, s in runs]
    # one log of the whole command (each run also has its own test.log); same name -> replaced
    what = "all" if args.all else "_".join(args.method)
    session = log_dir(tag, feeder) / f"{args.split}_{what[:80]}_f{feeder}.log"
    with RunLog(session) as log:
        log("command: python " + " ".join(sys.argv))
        log(f"tag '{tag}', evaluating {len(runs)} runs on feeder {feeder}, {args.split} days: {runs}")
        if args.jobs > 1 and len(jobs) > 1:
            with mp.get_context("spawn").Pool(min(args.jobs, len(jobs))) as pool:
                for msg in pool.imap_unordered(_job, jobs):
                    log(msg)
        else:
            for j in jobs:
                log(_job(j))
        rel = Path(root).relative_to(ROOT) if Path(root).is_relative_to(ROOT) else Path(root)
        log(f"next: python -m plots.test_figures --feeder {feeder}"
            + (f" --results {rel}" if str(rel) != "results" else "")
            + (f" --split {args.split}" if args.split != "test" else ""))


if __name__ == "__main__":
    main()
