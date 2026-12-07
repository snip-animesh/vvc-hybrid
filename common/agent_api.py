"""
common/agent_api.py — THE SHARED AGENT INTERFACE
=================================================
Every method we compare (rule-based, DQN, PPO, SAC) is a class that inherits
from one of the two base classes below and provides the SAME six functions:

    act(obs, deterministic)          -> action dict          (choose an action)
    observe(obs, action, r, r_vec,
            next_obs, terminated,
            truncated, info)         -> None                 (store one transition)
    ready()                          -> bool                 (time to train?)
    update()                         -> dict of floats       (train once, return losses)
    save(path)                       -> None                 (write model to a file)
    load(path)                       -> None                 (read model from a file)

Because every agent looks the same from outside, ONE train.py and ONE
evaluate.py work for every method.

Which base class to use:
    BaseAgent         learning agents: DQN (Animesh), PPO and SAC (Lu).
                      All six functions must be written, or Python raises an
                      error when the agent is created (so nothing is forgotten).
    NonLearningAgent  fixed policies: the rule-based baseline (Animesh).
                      Only act() must be written; the rest do nothing.

How train.py uses an agent (Lu writes train.py):

    obs, info = env.reset(seed=seed)
    for step in range(total_steps):
        action = agent.act(obs)                                  # explore
        next_obs, r, terminated, truncated, info = env.step(action)
        agent.observe(obs, action, r, info["r_vec"],
                      next_obs, terminated, truncated, info)
        if agent.ready():
            logs = agent.update()                                # train
        obs = env.reset()[0] if (terminated or truncated) else next_obs

How evaluate.py uses an agent (Animesh writes evaluate.py):

    agent.load(path)
    action = agent.act(obs, deterministic=True)                  # no exploration

THE GOLDEN RULE: only numpy arrays (and plain Python numbers/bools/dicts)
cross between the environment and the agent. Each agent moves data to the GPU
and back INSIDE its own file. The environment never touches torch.

RULE: change this file only when BOTH of us agree, and log it in CHANGELOG.txt.

Quick self-test (run from the vvc-hybrid folder):
    python -m common.agent_api
"""

from abc import ABC, abstractmethod
from typing import Dict

import numpy as np

from common.spec import (VVCSpec, SPEC_13, SPEC_123, N_OBJ,
                         random_action, check_action, check_obs)


# =============================================================================
# 1. SMALL HELPERS SHARED BY ALL AGENTS
# =============================================================================
def bootstrap_mask(terminated: bool, truncated: bool) -> float:
    """1.0 if the agent should use the value of next_obs, 0.0 if not.

    terminated (power flow failed): the episode really ended -> 0.0
    truncated  (end of the day)   : the feeder goes on        -> 1.0
    Use it in targets as:  target = r + gamma * mask * V(next_obs)
    (truncated is not needed in the formula; it is an argument only so the
    rule is written in one place and nobody mixes the two flags up.)
    """
    return 0.0 if terminated else 1.0


def resolve_device(requested: str = "cpu") -> str:
    """'cuda' if it was asked for AND a GPU is available, otherwise 'cpu'.
    Learning agents call this once in __init__ and keep the result."""
    if requested.startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                return requested
        except ImportError:
            pass
        print(f"[agent_api] '{requested}' not available, using cpu")
    return "cpu"


def set_global_seed(seed: int) -> None:
    """Seed numpy and (if installed) torch, so runs can be repeated."""
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# =============================================================================
# 2. BASE CLASS FOR LEARNING AGENTS (DQN, PPO, SAC)
# =============================================================================
class BaseAgent(ABC):
    """Parent class of every learning agent.

    Arguments of __init__:
        spec : VVCSpec of the feeder (from common.spec). Use it to size the
               networks, never hard-coded numbers:
                   spec.obs_dim    input size
                   spec.disc_dims  one categorical head per entry, of that size
                   spec.cont_dim   size of the Gaussian (continuous) head
                   spec.n_obj      number of critic heads in multi-critic (3)
        cfg  : the whole config dict from configs/base.yaml, with
               cfg["method"] set by make_agent() (e.g. "sac_multi").
               Read your own section, e.g. cfg["sac"]["lr"], and the
               method's options, e.g. cfg["methods"][cfg["method"]]["critic"].
        seed : random seed of this run.

    A child class must call  super().__init__(spec, cfg, seed)  FIRST, then
    build its networks (so the seed is set before any weights are created).
    """

    def __init__(self, spec: VVCSpec, cfg: dict, seed: int):
        self.spec = spec
        self.cfg = cfg
        self.seed = seed
        self.method = cfg.get("method", self.__class__.__name__)
        self.gamma = cfg.get("train", {}).get("gamma", 0.95)
        self.device = resolve_device(cfg.get("train", {}).get("device", "cpu"))
        self.rng = np.random.default_rng(seed)     # use for any numpy randomness
        set_global_seed(seed)
        self.n_updates = 0                         # count of update() calls (for logging)

    # ---------------------------------------------------------------- act
    @abstractmethod
    def act(self, obs: np.ndarray, deterministic: bool = False) -> dict:
        """Choose an action for ONE observation.

        obs           : np.ndarray float32, shape (spec.obs_dim,)
        deterministic : False while training (sample / explore),
                        True when evaluating (argmax of categorical heads,
                        tanh(mean) of the Gaussian head, no epsilon).
        returns       : {"disc": int64 array (spec.n_disc,),
                         "cont": float32 array (spec.cont_dim,) in [-1, 1]}
                        Build it with common.spec.make_action(disc, cont).

        PPO tip: anything update() needs later about this action (pre-tanh
        sample, log-probability, values) can be kept in self._last here and
        picked up in observe(), which is always called right after.
        """

    # ------------------------------------------------------------ observe
    @abstractmethod
    def observe(self, obs: np.ndarray, action: dict, r: float, r_vec: np.ndarray,
                next_obs: np.ndarray, terminated: bool, truncated: bool,
                info: dict) -> None:
        """Store one transition (called once after every env.step).

        obs, next_obs : np.ndarray float32, shape (spec.obs_dim,)
                        At the end of a day, next_obs is the LAST state of
                        that day (train.py resets the env only afterwards).
        action        : the dict that act() returned
        r             : float, scalar reward (= r_vec.sum()) -> single-critic
        r_vec         : np.ndarray (3,), order (cost, switch, volt) -> multi-critic
        terminated    : True only if the power flow failed -> do NOT bootstrap
        truncated     : True at the end of the day          -> DO bootstrap
                        (see bootstrap_mask above)
        info          : the env's info dict (rarely needed by agents)
        """

    # -------------------------------------------------------------- ready
    @abstractmethod
    def ready(self) -> bool:
        """Should train.py call update() now?
        PPO: True when the rollout buffer is full (e.g. 2048 steps).
        SAC: True once the buffer holds more than warmup_steps transitions.
        DQN: True once the buffer holds at least one batch."""

    # ------------------------------------------------------------- update
    @abstractmethod
    def update(self) -> Dict[str, float]:
        """Train once and return numbers to log, e.g.
        {"loss_actor": 0.12, "loss_critic": 3.4, "alpha_cont": 0.05}.
        Values must be plain Python floats (use .item() on tensors).
        PPO: also clear the rollout buffer here after training.
        Increase self.n_updates by 1."""

    # ------------------------------------------------------- save / load
    @abstractmethod
    def save(self, path: str) -> None:
        """Write everything needed to act again to ONE file, e.g.
        results/13/sac_multi/seed0/model.pt (torch.save of the state_dicts).
        Optimisers and buffers are not needed: we only evaluate saved models."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Read the file written by save(). After load(), act(obs, True) must
        give the same actions as the agent that was saved. Use
        torch.load(path, map_location=self.device)."""


# =============================================================================
# 3. BASE CLASS FOR FIXED POLICIES (rule-based baseline)
# =============================================================================
class NonLearningAgent(BaseAgent):
    """A policy that never learns. Only act() must be written.
    observe/update do nothing, ready() is always False, save/load do nothing,
    so train.py and evaluate.py can run it exactly like a learning agent."""

    def observe(self, obs, action, r, r_vec, next_obs, terminated, truncated, info) -> None:
        pass

    def ready(self) -> bool:
        return False

    def update(self) -> Dict[str, float]:
        return {}

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass


class RandomAgent(NonLearningAgent):
    """Picks a uniformly random valid action. Useful as a sanity check:
    every real method should do better than this."""

    def act(self, obs: np.ndarray, deterministic: bool = False) -> dict:
        return random_action(self.spec, self.rng)


# =============================================================================
# 4. A QUICK CHECK ANY AGENT CAN BE PUT THROUGH (use in tests/)
# =============================================================================
def smoke_test_agent(agent: BaseAgent, n_steps: int = 5) -> None:
    """Feed the agent random observations and fake rewards and check that it
    follows this interface. Does not need the environment.
        from common.agent_api import smoke_test_agent
        smoke_test_agent(my_agent)
    """
    spec = agent.spec
    rng = np.random.default_rng(0)
    obs = rng.standard_normal(spec.obs_dim).astype(np.float32)
    check_obs(spec, obs)
    for t in range(n_steps):
        for det in (False, True):
            a = agent.act(obs, deterministic=det)
            check_action(spec, a)
        next_obs = rng.standard_normal(spec.obs_dim).astype(np.float32)
        r_vec = rng.standard_normal(N_OBJ).astype(np.float32)
        agent.observe(obs, a, float(r_vec.sum()), r_vec, next_obs,
                      terminated=False, truncated=(t == n_steps - 1), info={})
        if agent.ready():
            logs = agent.update()
            assert isinstance(logs, dict), "update() must return a dict"
            assert all(isinstance(v, float) for v in logs.values()), \
                "update() must return plain Python floats"
        obs = next_obs
    print(f"[agent_api] smoke test passed: {agent.method} on feeder {spec.feeder}")


# =============================================================================
# SELF-TEST:  python -m common.agent_api
# =============================================================================
if __name__ == "__main__":
    cfg = {"method": "random", "train": {"device": "cpu", "gamma": 0.95}}
    for spec in (SPEC_13, SPEC_123):
        smoke_test_agent(RandomAgent(spec, cfg, seed=0))

    # A learning agent that forgets one of the six functions cannot be created:
    class Incomplete(BaseAgent):
        def act(self, obs, deterministic=False):
            return random_action(self.spec, self.rng)
    try:
        Incomplete(SPEC_13, cfg, seed=0)
        raise RuntimeError("Incomplete agent should have failed")
    except TypeError:
        print("[agent_api] missing functions are caught: OK")

    assert bootstrap_mask(terminated=False, truncated=True) == 1.0
    assert bootstrap_mask(terminated=True, truncated=False) == 0.0
    print("agent_api.py self-test passed")
