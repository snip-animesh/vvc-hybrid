"""
envs/__init__.py — one function to create any environment (Animesh)
====================================================================
train.py and evaluate.py never create an environment class directly.
They call make_env(...), or make_env_for_method(...) which also picks the
right mode for a method name:

    from envs import make_env, make_env_for_method
    env = make_env(feeder="13", split="train", cfg=cfg)               # agent controls everything
    env = make_env(feeder="13", split="train", cfg=cfg, mock=True)    # Lu's mock env (testing)
    env = make_env_for_method("rule", feeder="13", split="test", cfg=cfg)
    env = make_env_for_method("sac_multi_loss", feeder="13", split="train", cfg=cfg)
    env = make_env_for_method("sac_single_tsv-4", feeder="13", split="train", cfg=cfg)   # r_vec[2] x 4

Imports are done inside the functions (not at the top) so that
"from envs import devices" inside vvc_der_env.py never runs into a circular import.
"""

import re


def env_options_for_method(method: str) -> dict:
    """Environment settings implied by a method name:
        rule          -> OpenDSS's own regulator/capacitor controllers (builtin_control=True)
        *_loss        -> loss-only reward (the ablation)
        *_tsv-<f>     -> voltage term of r_vec multiplied by f (term_scale = [1, 1, f]);
                         term-scale invariance test, next_experiments.md B (2026-12-06)
        anything else -> agent controls all devices, reward (1), term_scale None (no scaling)
    Example: "ppo_single_tsv-0.25" -> {"builtin_control": False, "reward_mode": "cost",
                                       "term_scale": [1.0, 1.0, 0.25]}"""
    m = re.search(r"_tsv-([0-9.]+)", method)
    return {
        "builtin_control": method == "rule" or method.startswith("rule_"),
        "reward_mode": "loss" if "_loss" in method else "cost",
        "term_scale": [1.0, 1.0, float(m.group(1))] if m else None,
    }


def make_env(feeder: str = "13", split: str = "train", cfg: dict = None,
             reward_mode: str = None, builtin_control: bool = False, mock: bool = False,
             term_scale=None):
    """Create the real feeder environment, or Lu's mock environment if mock=True.

    feeder          : "13" or "123"
    split           : "train" (first 70% of days), "test" (last 30%) or "all"
    cfg             : config dict from configs/base.yaml (loaded automatically if None)
    reward_mode     : "cost" (reward 1) or "loss" (ablation); None = take it from cfg
    builtin_control : True only for the rule-based baseline
    mock            : True = envs/mock_env.py (same interface, toy dynamics)
    term_scale      : 3 factors multiplying r_vec (cost, switch, volt); None = no scaling
    """
    if mock:
        try:
            from envs.mock_env import MockVVCEnv
        except ImportError as e:
            raise ImportError("envs/mock_env.py must define class MockVVCEnv "
                              "(Lu's file)") from e
        return MockVVCEnv(feeder=feeder, split=split, cfg=cfg, term_scale=term_scale)

    from envs.vvc_der_env import VVCDEREnv, load_config
    if cfg is None:
        cfg = load_config()
    return VVCDEREnv(feeder=feeder, split=split, cfg=cfg,
                     reward_mode=reward_mode, builtin_control=builtin_control,
                     term_scale=term_scale)


def make_env_for_method(method: str, feeder: str = "13", split: str = "train",
                        cfg: dict = None, mock: bool = False):
    """make_env with the mode that a method name needs (see env_options_for_method)."""
    return make_env(feeder=feeder, split=split, cfg=cfg, mock=mock,
                    **env_options_for_method(method))