"""
tests/test_agents.py — automatic checks of the learning side (Lu)
==================================================================
Run from the vvc-hybrid folder:
    python -m pytest tests/test_agents.py -v

Needs NO OpenDSS: every learning check runs on envs/mock_env.py, where the
best action is known. Agents that are not written yet are SKIPPED, not failed,
so this file can be run from day one:
    agents/dqn_multihead.py  -> class MultiHeadDQN   (Animesh)
    agents/ppo_hybrid.py     -> class HybridPPO      (Lu)
    agents/sac_hybrid.py     -> class HybridSAC      (Lu)

Example output while PPO and SAC are still empty files (on the GPU server):
    tests/test_agents.py::test_mock_matches_real_spec PASSED
    tests/test_agents.py::test_agent_interface[dqn] PASSED
    tests/test_agents.py::test_agent_interface[ppo_multi] SKIPPED (agents.ppo_hybrid.HybridPPO not written yet)
    ...
    ========== 13 passed, 26 skipped in ...s ==========
(on a machine without a GPU: 12 passed, 27 skipped)
"""

import copy
import importlib
import os
import tempfile

import numpy as np
import pytest

from common.spec import (SPEC_13, SPEC_123, EPISODE_LEN, INFO_KEYS,
                         random_action, check_obs, check_info, check_action)
from common.agent_api import BaseAgent, RandomAgent, smoke_test_agent
from envs import make_env
from envs.mock_env import MockVVCEnv
from envs.vvc_der_env import load_config

# method name -> (module, class). The critic variants share the class of their
# algorithm; the class reads cfg["methods"][method] to know which variant it is.
AGENTS = {
    "dqn":         ("agents.dqn_multihead", "MultiHeadDQN"),
    "ppo_multi":   ("agents.ppo_hybrid", "HybridPPO"),
    "ppo_single":  ("agents.ppo_hybrid", "HybridPPO"),
    "ppo_noscale": ("agents.ppo_hybrid", "HybridPPO"),
    "sac_multi":   ("agents.sac_hybrid", "HybridSAC"),
    "sac_single":  ("agents.sac_hybrid", "HybridSAC"),
    "sac_noscale": ("agents.sac_hybrid", "HybridSAC"),
}

# environment steps for the learning check on the mock env, and the share of the
# gap between a random policy and the best policy that the agent must close.
# Example: random -93, best -0.1, share 0.8 -> the agent must reach > -18.7
LEARN_STEPS = {"dqn": 3000, "ppo_multi": 30000, "sac_multi": 6000}
LEARN_SHARE = 0.8
EVAL_DAYS = (403, 410, 420)               # fixed mock test days for every evaluation


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def base_cfg():
    cfg = load_config()
    try:                                                   # use the GPU only if there is one
        import torch
        if not torch.cuda.is_available():
            cfg["train"]["device"] = "cpu"
    except ImportError:
        cfg["train"]["device"] = "cpu"
    return cfg


def agent_class(method: str):
    """The class for a method, or SKIP the test if it is not written yet.
    Example: agent_class("dqn") -> MultiHeadDQN"""
    module, name = AGENTS[method]
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        pytest.skip(f"{module}.{name} not written yet")


def build(method: str, spec, cfg: dict, seed: int = 0) -> BaseAgent:
    """Example: build("sac_single", SPEC_13, cfg) -> HybridSAC with cfg["method"] = "sac_single" """
    cfg = copy.deepcopy(cfg)
    cfg["method"] = method
    return agent_class(method)(spec, cfg, seed)


def train(agent: BaseAgent, env, steps: int, seed: int = 0) -> None:
    """The same loop as train.py (see common/agent_api.py)."""
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        a = agent.act(obs)
        nxt, r, term, trunc, info = env.step(a)
        agent.observe(obs, a, r, info["r_vec"], nxt, term, trunc, info)
        if agent.ready():
            agent.update()
        obs = env.reset()[0] if (term or trunc) else nxt


def mean_return(policy, env, days=EVAL_DAYS) -> float:
    """Average day return of policy(obs) -> action over fixed days.
    Example: mean_return(env.best_action, env) -> -0.10 on the 13-bus mock"""
    total = 0.0
    for d in days:
        obs, _ = env.reset(options={"day": d})
        while True:
            obs, r, term, trunc, _ = env.step(policy(obs))
            total += r
            if term or trunc:
                break
    return total / len(days)


# -----------------------------------------------------------------------------
# 1. The mock environment
# -----------------------------------------------------------------------------
def test_mock_matches_real_spec():
    """Mock and real env share the exact same shapes.
    Example: MockVVCEnv("13").vvc_spec == SPEC_13 (obs 20, disc (33, 2, 2), cont 4)"""
    assert MockVVCEnv("13").vvc_spec == SPEC_13
    assert MockVVCEnv("123").vvc_spec == SPEC_123


def test_make_env_returns_mock():
    """make_env(..., mock=True) gives the mock env (this is how train.py switches)."""
    assert isinstance(make_env("13", "train", None, mock=True), MockVVCEnv)


@pytest.mark.parametrize("feeder", ["13", "123"])
def test_mock_api(feeder):
    """reset/step follow spec.py; the day ends with truncated=True after 48 steps;
    info has every key; r == sum(r_vec)."""
    env = MockVVCEnv(feeder)
    sp = env.vvc_spec
    obs, info = env.reset(seed=0)
    check_obs(sp, obs)
    rng = np.random.default_rng(0)
    for k in range(EPISODE_LEN):
        obs, r, term, trunc, info = env.step(random_action(sp, rng))
        check_obs(sp, obs)
        check_info(info)
        assert abs(r - float(info["r_vec"].sum())) < 1e-5
        assert not term and trunc == (k == EPISODE_LEN - 1)


def test_mock_best_beats_random():
    """The known best action must be far better than random.
    Example: best -0.10, random about -93 per day."""
    env = MockVVCEnv("13")
    rng = np.random.default_rng(0)
    best = mean_return(env.best_action, env)
    rand = mean_return(lambda o: random_action(SPEC_13, rng), env)
    assert best > -1.0 and rand < -20.0


def test_mock_same_seed_same_episode():
    """Same seed -> same day and same first observation."""
    o1, i1 = MockVVCEnv("13").reset(seed=3)
    o2, i2 = MockVVCEnv("13").reset(seed=3)
    assert i1["day"] == i2["day"] and np.allclose(o1, o2)


def test_log_rows():
    """episode_row / run_eval (plots/train_curves.py) give exactly the columns of
    spec.TRAIN_LOG_COLUMNS / EVAL_LOG_COLUMNS. Example episode row:
        {"env_step": 48, "episode": 1, "day": 342, "return": -101.9, ...}"""
    from common.spec import TRAIN_LOG_COLUMNS, EVAL_LOG_COLUMNS
    from plots.train_curves import episode_row, run_eval
    env = MockVVCEnv("13")
    agent = RandomAgent(SPEC_13, {"method": "random"}, 0)
    obs, _ = env.reset(seed=0)
    infos, rewards = [], 0.0
    while True:
        obs, r, term, trunc, info = env.step(agent.act(obs))
        infos.append(info)
        rewards += r
        if term or trunc:
            break
    row = episode_row(infos, env_step=48, episode=1)
    assert tuple(row) == TRAIN_LOG_COLUMNS and abs(row["return"] - rewards) < 1e-3
    ev = run_eval(agent, MockVVCEnv("13", "test"), [403, 404], env_step=48)
    assert tuple(ev) == EVAL_LOG_COLUMNS and 0.0 <= ev["test_viol_freq"] <= 100.0


# -----------------------------------------------------------------------------
# 2. Ready-made agents of common/agent_api.py and the rule-based baseline
# -----------------------------------------------------------------------------
def test_random_and_rule_agents(base_cfg):
    """Both fixed policies follow the 6-function interface on both feeders."""
    from baselines.rule_based import RuleBasedPolicy
    for spec in (SPEC_13, SPEC_123):
        smoke_test_agent(RandomAgent(spec, {**base_cfg, "method": "random"}, 0))
        smoke_test_agent(RuleBasedPolicy(spec, {**base_cfg, "method": "rule"}, 0))


# -----------------------------------------------------------------------------
# 3. Every learning agent (skipped until its file is written)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("method", list(AGENTS))
def test_agent_interface(method, base_cfg):
    """smoke_test_agent on both feeders: valid actions in both modes, observe,
    ready/update return plain floats. Example: test_agent_interface[sac_single]"""
    for spec in (SPEC_13, SPEC_123):
        agent = build(method, spec, base_cfg)
        assert isinstance(agent, BaseAgent) and agent.method == method
        smoke_test_agent(agent, n_steps=8)


@pytest.mark.parametrize("method", list(AGENTS))
def test_agent_deterministic(method, base_cfg):
    """act(obs, deterministic=True) twice on the same obs gives the same action
    (needed so that test-day evaluation is repeatable)."""
    agent = build(method, SPEC_13, base_cfg)
    obs = np.random.default_rng(1).standard_normal(SPEC_13.obs_dim).astype(np.float32)
    a1, a2 = agent.act(obs, deterministic=True), agent.act(obs, deterministic=True)
    check_action(SPEC_13, a1)
    assert np.array_equal(a1["disc"], a2["disc"]) and np.allclose(a1["cont"], a2["cont"])


@pytest.mark.parametrize("method", ["dqn", "ppo_multi", "sac_multi"])
def test_agent_save_load(method, base_cfg):
    """A loaded agent acts exactly like the saved one.
    Example: save -> results/.../model.pt -> new agent (other seed) -> load -> same action"""
    env = MockVVCEnv("13")
    agent = build(method, SPEC_13, base_cfg, seed=0)
    train(agent, env, 300)                                      # change the weights a little
    path = os.path.join(tempfile.mkdtemp(), "model.pt")
    agent.save(path)
    other = build(method, SPEC_13, base_cfg, seed=9)
    other.load(path)
    obs, _ = env.reset(options={"day": 403})
    a1, a2 = agent.act(obs, True), other.act(obs, True)
    assert np.array_equal(a1["disc"], a2["disc"]) and np.allclose(a1["cont"], a2["cont"], atol=1e-6)


@pytest.mark.parametrize("method", ["dqn", "ppo_multi", "sac_multi"])
def test_agent_uses_gpu_when_asked(method, base_cfg):
    """With train.device = cuda and a GPU present, the agent runs on the GPU."""
    try:
        import torch
    except ImportError:
        pytest.skip("torch not installed")
    if not torch.cuda.is_available():
        pytest.skip("no GPU on this machine")
    cfg = copy.deepcopy(base_cfg)
    cfg["train"]["device"] = "cuda"
    assert build(method, SPEC_13, cfg).device.startswith("cuda")


@pytest.mark.parametrize("method", ["dqn", "ppo_multi", "sac_multi"])
def test_agent_learns_mock(method, base_cfg):
    """After LEARN_STEPS[method] steps on the mock env, the greedy policy must close
    80% of the gap between random and best.
    Example (DQN, 3000 steps): random -93, best -0.1, agent about -0.6 -> pass.
    If a correct agent is just slower, raise its LEARN_STEPS rather than the share."""
    cfg = copy.deepcopy(base_cfg)
    cfg["dqn"]["eps_decay_steps"] = 1500                       # faster schedule for this small test
    cfg["dqn"]["target_copy_steps"] = 200
    env = MockVVCEnv("13")
    agent = build(method, SPEC_13, cfg, seed=0)
    train(agent, env, LEARN_STEPS[method])
    rng = np.random.default_rng(0)
    rand = mean_return(lambda o: random_action(SPEC_13, rng), env)
    best = mean_return(env.best_action, env)
    got = mean_return(lambda o: agent.act(o, deterministic=True), env)
    need = rand + LEARN_SHARE * (best - rand)
    print(f"{method}: random {rand:.1f}, best {best:.2f}, agent {got:.2f} (needs > {need:.1f})")
    assert got > need, f"{method} did not learn the mock problem: {got:.2f} <= {need:.2f}"


# -----------------------------------------------------------------------------
# 4. make_agent in agents/__init__.py (Lu)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("method", list(AGENTS) + ["rule"])
def test_make_agent(method, base_cfg):
    """make_agent(method, spec, cfg, seed) returns the right agent with
    agent.method == method. Example: make_agent("ppo_single", SPEC_13, cfg, 0) -> HybridPPO"""
    pkg = importlib.import_module("agents")
    if not hasattr(pkg, "make_agent"):
        pytest.skip("agents/__init__.py has no make_agent() yet")
    if method != "rule":
        agent_class(method)                                    # skip if its class is missing
    agent = pkg.make_agent(method, SPEC_13, copy.deepcopy(base_cfg), 0)
    assert isinstance(agent, BaseAgent) and agent.method == method


# -----------------------------------------------------------------------------
# 5. term-scale suffix "_tsv-<f>" (experiment B, 2026-12-06)
# -----------------------------------------------------------------------------
def test_tsv_suffix_is_the_plain_method(base_cfg):
    """'_tsv-<f>' is handled by the env only: same agent class and same weights w
    as the plain method. Example: 'sac_single_tsv-4' -> base 'sac_single', w = base w."""
    from agents import base_method
    from agents.networks import method_options
    assert base_method("sac_single_tsv-4") == "sac_single"
    assert base_method("ppo_multi_tsv-0.25") == "ppo_multi"
    cfg = copy.deepcopy(base_cfg)
    cfg["method"] = "ppo_noscale"
    w_plain = method_options(cfg)["w"]
    cfg["method"] = "ppo_noscale_tsv-4"
    assert method_options(cfg)["w"] == w_plain


def test_mock_term_scale():
    """term_scale multiplies r_vec (r = r_vec.sum()), the other info values do not change.
    Example: term_scale [1, 1, 4] -> r_vec[2] four times the plain one."""
    plain, scaled = MockVVCEnv("13"), MockVVCEnv("13", term_scale=[1.0, 1.0, 4.0])
    assert np.allclose(plain.term_scale, 1.0)
    o1, _ = plain.reset(seed=5)
    o2, _ = scaled.reset(seed=5)
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = random_action(SPEC_13, rng)
        _, r1, *_, i1 = plain.step(a)
        _, r2, *_, i2 = scaled.step(a)
        assert np.allclose(i2["r_vec"], i1["r_vec"] * [1.0, 1.0, 4.0])
        assert abs(r2 - float(i2["r_vec"].sum())) < 1e-5
        assert i2["cost_usd"] == i1["cost_usd"] and i2["viol_mag"] == i1["viol_mag"]


def test_train_refuses_tsv_without_term_scale():
    """train.check_term_scale: a '_tsv-<f>' run stops if the env does not scale as asked."""
    from train import check_term_scale
    check_term_scale("sac_multi", MockVVCEnv("13"))                       # plain: nothing to check
    check_term_scale("sac_multi_tsv-4", MockVVCEnv("13", term_scale=[1, 1, 4]))
    with pytest.raises(RuntimeError):
        check_term_scale("sac_multi_tsv-4", MockVVCEnv("13"))             # not scaled
    with pytest.raises(RuntimeError):
        check_term_scale("sac_multi_tsv-4", object())                     # no term_scale at all
