"""
train.py — ONE training loop for every method (Lu)
==================================================
Usage (from the vvc-hybrid folder, conda activate vvc-rl):

    python train.py --method sac_multi --feeder 13 --seeds 0
    python train.py --method ppo_multi --feeder 13 --seeds 0 1 2 3 4 --jobs 5
    python train.py --method sac_multi_w3-4 --feeder 13 --seeds 0 1 2 3 4 --jobs 5
    python train.py --method rule --feeder 13                    # one evaluation, no training
    python train.py --method sac_multi --steps 300000 --seeds 0 --tag pilot   # pilot run
    python train.py --method sac_multi --mock --steps 6000       # quick code check, fake env

Every run writes to  results/<feeder>/<method>/seed<k>/  (common/spec.py section 11):
    config.json       the full config of this run (+ feeder, seed, tag, mock, device, eval days)
    train_log.csv     one row per training day     (plots/train_curves.episode_row)
    eval_log.csv      one row per evaluation       (plots/train_curves.run_eval)
    update_log.csv    mean of agent.update() numbers between evaluations (debugging only)
    model.pt          the agent at the end of training (not for rule)
    train.log         every progress line of this run, each line with its time
                      (and the full traceback if the run crashed)
and one log of the whole command:  logs/train_<method>_f<feeder>_s<seeds>.log

TAGS keep side experiments away from the final results (names never contain a time):
    --tag pilot   -> results/pilot/<feeder>/...   and logs/pilot/...
    --mock        -> tag "mock" (or "mock_<tag>"): results/mock/..., logs/mock/...
    no tag        -> results/<feeder>/...  and logs/  (the final experiments)
Plot a tag with  --results results/pilot.

RE-RUNS: running the same method + feeder + seed (+ tag) again REPLACES that run:
its folder is deleted first (old model, logs and test results included), so a
folder never mixes files of two runs. Command logs of the same name are replaced too.

The loop is exactly the one of common/agent_api.py:
    act -> env.step -> observe -> (update if ready) -> reset at the end of a day
Evaluations run the agent deterministically on eval_days fixed days, evenly
spaced over the VALIDATION split (NEW 2026-12-07; was the test split), at step 0,
every eval_every steps and at the end. The eval_log columns keep their "test_"
names (spec.py section 11), but the days are validation days.
The rule-based policy does not learn, so it is only evaluated once (env_step 0).

OpenDSS has ONE engine per process, so parallel runs use separate processes
(--jobs). With train.device = cuda, run i uses GPU i % (number of GPUs).
"""

import argparse
import copy
import json
import multiprocessing as mp
import re
import shutil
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
from plots.train_curves import episode_row, run_eval

ROOT = Path(__file__).resolve().parent


def pick_eval_days(test_days, n: int) -> np.ndarray:
    """n test days evenly spaced over the test split, always the same.
    Example: test days 403..575, n = 30 -> [403, 409, 415, ..., 575]"""
    test_days = np.asarray(test_days)
    if n >= len(test_days):
        return test_days
    return test_days[np.linspace(0, len(test_days) - 1, n).round().astype(int)]


def _write_csv(rows, path: Path) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class RunLog:
    """Prints a message AND writes it to a log file, EVERY line with its time, so
    the progress lines survive the terminal.
    Example:
        with RunLog(out / "train.log", "[sac_multi f13 s0] ") as log:
            log("step 10000/100000 ...")
    -> terminal and train.log:  2026-12-01 11:29:23 [sac_multi f13 s0] step 10000/100000 ...
    An error inside the with block is written to the file (full traceback, each line
    with the time) and raised again. mode "w" (default) replaces an old file."""

    def __init__(self, path: Path, prefix: str = "", mode: str = "w"):
        self.path, self.prefix = Path(path), prefix
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, mode)

    def __call__(self, msg: str, echo: bool = True) -> None:
        """echo=False: only into the file (the caller prints it some other way)."""
        t = now()
        lines = [f"{t} {self.prefix}{part}" for part in str(msg).splitlines() or [""]]
        if echo:
            print("\n".join(lines), flush=True)
        self.f.write("\n".join(lines) + "\n")
        self.f.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            import traceback
            self(f"FAILED: {exc_type.__name__}: {exc}")
            self("".join(traceback.format_exception(exc_type, exc, tb)).rstrip(), echo=False)
        self.f.close()
        return False


# ----------------------------------------------------------------------------- tags
_TAG_OK = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")


def resolve_tag(tag: str = None, mock: bool = False) -> str:
    """Folder tag of a command: None/"" -> "" (final results); --mock always adds "mock".
    Examples: (None, False) -> "",  ("pilot", False) -> "pilot",
              (None, True) -> "mock",  ("pilot", True) -> "mock_pilot"
    A tag must start with a letter (so it can never be a feeder name like "13")
    and must not be "figures"."""
    tag = tag or ""
    if tag and (not _TAG_OK.match(tag) or tag == "figures"):
        raise ValueError(f"bad tag '{tag}': use letters, digits, _ or -, starting with a letter")
    if mock:
        tag = f"mock_{tag}" if tag and not tag.startswith("mock") else (tag or "mock")
    return tag


def tagged_root(results: str, tag: str) -> str:
    """results root of a tag. Example: ("results", "pilot") -> <project>/results/pilot"""
    root = Path(results) if Path(results).is_absolute() else ROOT / results
    return str(root / tag) if tag else str(root)


def log_dir(tag: str) -> Path:
    """logs/ for the final experiments, logs/<tag>/ for a tag."""
    return ROOT / "logs" / tag if tag else ROOT / "logs"


def run_one(method: str, feeder: str, seed: int, cfg: dict, results_root: str,
            mock: bool = False, tag: str = "") -> Path:
    """Train (or, for rule, evaluate) one method with one seed. Returns the run folder.
    An old folder of the same run is deleted first (re-runs always replace).
    Everything printed is also written to <run folder>/train.log."""
    cfg = copy.deepcopy(cfg)
    cfg["env"]["feeder"] = str(feeder)
    out = Path(run_dir(results_root, feeder, method, seed))
    replaced = out.exists() and any(out.iterdir())
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with RunLog(out / "train.log", f"[{method} f{feeder} s{seed}] ") as log:
        tr = cfg["train"]
        if replaced:
            log(f"old run folder deleted (re-run replaces it): {out}")
        log(f"start: tag='{tag}', mock={mock}, total_steps={tr['total_steps']}, "
            f"eval_every={tr['eval_every']}, eval_days={tr['eval_days']}, "
            f"device requested={tr['device']}, folder={out}")
        return _train(method, feeder, seed, cfg, out, mock, tag, log)


def _train(method, feeder, seed, cfg, out: Path, mock: bool, tag: str, log) -> Path:
    env = make_env_for_method(method, feeder, "train", cfg, mock=mock)
    # eval_env = make_env_for_method(method, feeder, "test", cfg, mock=mock)   # OLD: learning curves measured on test days
    eval_env = make_env_for_method(method, feeder, "val", cfg, mock=mock)      # NEW 2026-12-07: learning curves on validation days;
                                                                               #   test days stay unseen until evaluate.py
    agent = make_agent(method, env.vvc_spec, cfg, seed)          # sets cfg["method"]
    tr = cfg["train"]
    total, eval_every = int(tr["total_steps"]), int(tr["eval_every"])
    eval_days = pick_eval_days(eval_env.days, int(tr["eval_days"]))

    with open(out / "config.json", "w") as f:
        json.dump({**cfg, "feeder": str(feeder), "seed": int(seed), "tag": tag, "mock": bool(mock),
                   "device_used": agent.device, "eval_day_list": eval_days.tolist(),
                   "started": now()}, f, indent=2)
    log(f"agent {type(agent).__name__} on {agent.device}, {len(env.days)} train days, "
        f"eval days {eval_days.tolist()}")
    t0 = time.time()

    # ---- rule-based: nothing to train, one evaluation ----
    if isinstance(agent, NonLearningAgent):
        ev = run_eval(agent, eval_env, eval_days, 0)
        _write_csv([ev], out / "eval_log.csv")
        log(f"evaluated on {len(eval_days)} test days: cost {ev['test_cost_per_day']:.1f} $/day, "
            f"viol {ev['test_viol_freq']:.1f}% ({time.time() - t0:.0f} s)")
        return out

    # ---- learning agents ----
    train_rows, eval_rows, update_rows, upd_buf = [], [], [], []
    eval_rows.append(run_eval(agent, eval_env, eval_days, 0))
    _write_csv(eval_rows, out / "eval_log.csv")
    obs, _ = env.reset(seed=seed)
    infos, episode = [], 0
    for step in range(1, total + 1):
        action = agent.act(obs)
        next_obs, r, terminated, truncated, info = env.step(action)
        agent.observe(obs, action, r, info["r_vec"], next_obs, terminated, truncated, info)
        infos.append(info)
        if agent.ready():
            upd_buf.append(agent.update())
        if terminated or truncated:
            episode += 1
            train_rows.append(episode_row(infos, step, episode))
            infos = []
            obs, _ = env.reset()
        else:
            obs = next_obs

        if step % eval_every == 0 or step == total:
            ev = run_eval(agent, eval_env, eval_days, step)
            eval_rows.append(ev)
            if upd_buf:
                keys = upd_buf[-1].keys()
                update_rows.append({"env_step": step, "n_updates": agent.n_updates,
                                    **{k: float(np.mean([u[k] for u in upd_buf if k in u])) for k in keys}})
                upd_buf = []
            _write_csv(train_rows, out / "train_log.csv")
            _write_csv(eval_rows, out / "eval_log.csv")
            _write_csv(update_rows, out / "update_log.csv")
            el = time.time() - t0
            recent = np.mean([row["return"] for row in train_rows[-10:]]) if train_rows else float("nan")
            log(f"step {step}/{total} ep {episode} | train return (last 10) {recent:.2f} | "
                f"test cost {ev['test_cost_per_day']:.1f} $/day, viol {ev['test_viol_freq']:.1f}%, "
                f"switch {ev['test_switch_per_day']:.1f}/day | {el / 60:.1f} min, "
                f"ETA {el / step * (total - step) / 60:.1f} min")

    agent.save(str(out / "model.pt"))
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return out


def _run_job(args):
    """Wrapper for the process pool: (method, feeder, seed, cfg, root, mock, tag, device)."""
    method, feeder, seed, cfg, root, mock, tag, device = args
    cfg = copy.deepcopy(cfg)
    if device:
        cfg["train"]["device"] = device
    return str(run_one(method, feeder, seed, cfg, root, mock, tag))


def main():
    ap = argparse.ArgumentParser(description="Train one method on one feeder for one or more seeds.")
    ap.add_argument("--method", required=True, help="e.g. sac_multi, ppo_single, dqn, rule, sac_multi_w3-4")
    ap.add_argument("--feeder", default=None, help='"13" or "123" (default: env.feeder in the config)')
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: train.seeds in the config")
    ap.add_argument("--jobs", type=int, default=1, help="seeds run in parallel processes")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--results", default="results", help="results root folder")
    ap.add_argument("--steps", type=int, default=None, help="override train.total_steps")
    ap.add_argument("--eval-every", type=int, default=None, help="override train.eval_every")
    ap.add_argument("--eval-days", type=int, default=None, help="override train.eval_days")
    ap.add_argument("--device", default=None, help="override train.device (cpu, cuda, cuda:1)")
    ap.add_argument("--mock", action="store_true",
                    help="use envs/mock_env.py instead of OpenDSS (results/mock/, logs/mock/)")
    ap.add_argument("--tag", default=None,
                    help="side experiment, e.g. pilot -> results/pilot/, logs/pilot/ (no time in it)")
    args = ap.parse_args()
    try:
        tag = resolve_tag(args.tag, args.mock)
    except ValueError as e:
        ap.error(str(e))

    cfg = load_config(args.config)
    tr = cfg["train"]
    if args.steps is not None:
        tr["total_steps"] = args.steps
    if args.eval_every is not None:
        tr["eval_every"] = args.eval_every
    if args.eval_days is not None:
        tr["eval_days"] = args.eval_days
    if args.device is not None:
        tr["device"] = args.device
    feeder = str(args.feeder or cfg["env"]["feeder"])
    seeds = args.seeds if args.seeds is not None else tr["seeds"]
    if args.seeds is None and args.method.startswith("rule"):
        seeds = [0]                                   # deterministic policy: one run is enough
    root = tagged_root(args.results, tag)
    from agents import base_method
    if base_method(args.method) not in cfg["methods"]:        # check BEFORE any folder is deleted
        ap.error(f"unknown method '{args.method}' (known: {sorted(cfg['methods'])} "
                 f"+ _loss / _w3-<v>)")

    # one GPU per parallel run, round robin
    devices = [None] * len(seeds)
    if args.jobs > 1 and str(tr["device"]) == "cuda":
        import torch
        n_gpu = torch.cuda.device_count()
        if n_gpu > 0:
            devices = [f"cuda:{i % n_gpu}" for i in range(len(seeds))]

    jobs = [(args.method, feeder, s, cfg, root, args.mock, tag, d)
            for s, d in zip(seeds, devices)]
    # one log of the whole command (each run also has its own train.log); same name -> replaced
    seed_txt = "-".join(str(s) for s in seeds)
    session = log_dir(tag) / f"train_{args.method}_f{feeder}_s{seed_txt}.log"
    with RunLog(session) as log:
        log("command: python " + " ".join(sys.argv))
        log(f"tag '{tag}', seeds {list(seeds)}, jobs {args.jobs}, devices {devices}, results {root}")
        if args.jobs > 1 and len(jobs) > 1:
            with mp.get_context("spawn").Pool(min(args.jobs, len(jobs))) as pool:
                for path in pool.imap_unordered(_run_job, jobs):
                    log(f"finished: {path}")
        else:
            for j in jobs:
                log(f"finished: {_run_job(j)}")
        log("all done")


if __name__ == "__main__":
    main()
