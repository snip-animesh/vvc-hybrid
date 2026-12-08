"""
agents/__init__.py — one function to create any agent (Lu)
==========================================================
train.py and evaluate.py never import an agent class directly:

    from agents import make_agent
    agent = make_agent("sac_multi", env.vvc_spec, cfg, seed=0)

Method name -> class (the variant is read by the class from cfg["methods"]):
    rule                                  -> baselines.rule_based.RuleBasedPolicy
    dqn                                   -> agents.dqn_multihead.MultiHeadDQN
    ppo_multi, ppo_single, ppo_noscale    -> agents.ppo_hybrid.HybridPPO
    sac_multi, sac_single, sac_noscale    -> agents.sac_hybrid.HybridSAC
    + suffix "_loss" (loss-only reward, handled by the env) or "_w3-<v>"
      (voltage weight, handled by the agent), e.g. "sac_multi_w3-4",
      or "_tsv-<f>" (voltage term of r_vec multiplied by f, handled by the env;
      term-scale invariance, group 4 of experiment_plan.md), e.g. "sac_single_tsv-4"

Imports happen inside make_agent, so "import agents" stays cheap and the agent
files can import agents.networks without a circular import.
"""

import re

_SUFFIX = re.compile(r"(_loss|_w3-[0-9.]+|_tsv-[0-9.]+)$")

_CLASSES = {
    "rule": ("baselines.rule_based", "RuleBasedPolicy"),
    "dqn": ("agents.dqn_multihead", "MultiHeadDQN"),
    "ppo": ("agents.ppo_hybrid", "HybridPPO"),
    "sac": ("agents.sac_hybrid", "HybridSAC"),
}


def base_method(method: str) -> str:
    """'sac_multi_w3-4' -> 'sac_multi', 'ppo_multi_loss' -> 'ppo_multi',
    'ppo_single_tsv-0.25' -> 'ppo_single', 'dqn' -> 'dqn'"""
    while _SUFFIX.search(method):
        method = _SUFFIX.sub("", method)
    return method


def make_agent(method: str, spec, cfg: dict, seed: int = 0):
    """Create the agent of a method. Sets cfg["method"] = method first (as agreed),
    so the agent and the saved config.json know the exact name.
    Example: make_agent("ppo_single", SPEC_13, cfg, 0) -> HybridPPO (critic single)"""
    import importlib

    base = base_method(method)
    if base not in cfg.get("methods", {}):
        raise ValueError(f"unknown method '{method}': base '{base}' is not in cfg['methods'] "
                         f"({sorted(cfg.get('methods', {}))})")
    algo = cfg["methods"][base]["algo"]
    module, name = _CLASSES[algo]
    cfg["method"] = method
    cls = getattr(importlib.import_module(module), name)
    return cls(spec, cfg, seed)
