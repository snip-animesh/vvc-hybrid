"""
agents/dqn_multihead.py — multi-head DQN baseline (Animesh)
============================================================
The benchmark's DQN (repo algos/dqn.py), adapted to our contract:

  * ONE Q-network with ONE output head per device. Discrete devices keep their
    options (tap 0..32, capacitor 0/1). Every continuous set-point is cut into
    L levels (default 7) between -1 and +1, so it becomes a discrete head too.
  * Q of a full action = SUM of the chosen value of every head (the repo's
    "additive" trick), so we never list all action combinations.
  * Target (same as the repo):  y = r + gamma * mask * sum_k max_a Q_target_k(s', a)
    with mask = 0 only when the power flow failed (see common/agent_api.bootstrap_mask).
  * Epsilon-greedy exploration on the whole action, epsilon falling linearly.
  * Trained on the WEIGHTED scalar reward  w . r_vec  (DQN has a single critic), with the
    same w as PPO / SAC (agents.networks.method_options; base [1, 0.5, 1]). Before 2026-12-09
    it used the env's unweighted r = sum(r_vec), i.e. w = [1, 1, 1] (Lu: fixed, DQN retrained).

Example on the 13-bus feeder (spec.disc_dims = (33, 2, 2), 4 continuous set-points):
    head sizes      = [33, 2, 2, 7, 7, 7, 7]        -> 7 heads, 59 Q-values in total
    levels (L = 7)  = [-1, -0.667, -0.333, 0, 0.333, 0.667, 1]
    head choice     = [20, 1, 0, 6, 3, 1, 0]
    -> action       = {"disc": [20, 1, 0],
                       "cont": [1.0, 0.0, -0.667, -1.0]}
       i.e. tap 20, cap1 on, cap2 off, PV uses all solar, PV Q = 0,
            battery charges at 2/3 of rated power, diesel off.

Self-test (run from the vvc-hybrid folder):
    python -m agents.dqn_multihead
"""

import numpy as np
import torch
import torch.nn as nn

from common.spec import VVCSpec, make_action
from common.agent_api import BaseAgent, bootstrap_mask
from agents.networks import method_options


# =============================================================================
# 1. THE Q-NETWORK
# =============================================================================
class MultiHeadQNet(nn.Module):
    """MLP trunk + one linear output per head.

    Example (13-bus, hidden = [120, 120]):
        input  obs    : tensor (B, 20)          (NEW 2026-12-07: was 15 before the voltages were added)
        trunk         : 15 -> 120 -> 120   (ReLU)
        output layer  : 120 -> 59  (= 33 + 2 + 2 + 7 + 7 + 7 + 7), then split
        forward(obs)  : list of 7 tensors with shapes
                        (B, 33), (B, 2), (B, 2), (B, 7), (B, 7), (B, 7), (B, 7)
    """

    def __init__(self, obs_dim: int, head_sizes, hidden=(120, 120)):
        super().__init__()
        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        self.trunk = nn.Sequential(*layers)
        self.out = nn.Linear(last, int(sum(head_sizes)))
        self.head_sizes = [int(n) for n in head_sizes]

    def forward(self, obs: torch.Tensor):
        return list(torch.split(self.out(self.trunk(obs)), self.head_sizes, dim=1))


# =============================================================================
# 2. THE AGENT
# =============================================================================
class MultiHeadDQN(BaseAgent):
    """Reads its settings from cfg["dqn"] (configs/base.yaml):
        hidden [120, 120], lr 0.0005, levels 7, buffer_size 100000, batch_size 64,
        target_copy_steps 500, eps_start 1.0, eps_end 0.02, eps_decay_steps 20000
    and gamma from cfg["train"]["gamma"]."""

    def __init__(self, spec: VVCSpec, cfg: dict, seed: int = 0):
        super().__init__(spec, cfg, seed)                     # sets seed, device, gamma, rng
        d = cfg["dqn"]
        w = method_options(cfg)["w"] if "methods" in cfg else cfg.get("train", {}).get("w", [1.0, 1.0, 1.0])
        self.w = np.asarray(w, dtype=np.float32)                 # (3,), same w as PPO / SAC
        self.levels = int(d.get("levels", 7))
        self.batch_size = int(d.get("batch_size", 64))
        self.copy_steps = int(d.get("target_copy_steps", 500))
        self.eps_start = float(d.get("eps_start", 1.0))
        self.eps_end = float(d.get("eps_end", 0.02))
        self.eps_decay = int(d.get("eps_decay_steps", 20000))
        self.learn_starts = int(d.get("learn_starts", self.batch_size))

        # continuous level k (0..L-1)  ->  u = -1 + 2k/(L-1)
        # L = 7: [-1, -0.667, -0.333, 0, 0.333, 0.667, 1]
        self.level_u = np.linspace(-1.0, 1.0, self.levels).astype(np.float32)
        self.n_disc = spec.n_disc
        self.head_sizes = list(spec.disc_dims) + [self.levels] * spec.cont_dim
        self.n_heads = len(self.head_sizes)

        hidden = d.get("hidden", [120, 120])
        self.q = MultiHeadQNet(spec.obs_dim, self.head_sizes, hidden).to(self.device)
        self.q_target = MultiHeadQNet(spec.obs_dim, self.head_sizes, hidden).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optim = torch.optim.Adam(self.q.parameters(), lr=float(d.get("lr", 0.0005)))

        # ---- replay buffer (numpy, on the CPU) ----
        n = int(d.get("buffer_size", 100000))
        self.buf_obs = np.zeros((n, spec.obs_dim), dtype=np.float32)
        self.buf_next = np.zeros((n, spec.obs_dim), dtype=np.float32)
        self.buf_idx = np.zeros((n, self.n_heads), dtype=np.int64)    # chosen option of every head
        self.buf_r = np.zeros(n, dtype=np.float32)
        self.buf_mask = np.zeros(n, dtype=np.float32)
        self.capacity, self.ptr, self.size = n, 0, 0

        self.env_steps = 0          # transitions seen (drives epsilon)
        self._last_idx = None       # head choices of the last act(), used by observe()

    # ------------------------------------------------------------------ helpers
    def epsilon(self) -> float:
        """Linear decay. Example (defaults): step 0 -> 1.0, step 10000 -> 0.51,
        step >= 20000 -> 0.02."""
        frac = min(1.0, self.env_steps / max(1, self.eps_decay))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def idx_to_action(self, idx: np.ndarray) -> dict:
        """Head choices -> contract action.
        Example (13-bus): [20, 1, 0, 6, 3, 1, 0]
            -> {"disc": [20, 1, 0], "cont": [1.0, 0.0, -0.667, -1.0]}"""
        return make_action(idx[:self.n_disc], self.level_u[idx[self.n_disc:]])

    def action_to_idx(self, action: dict) -> np.ndarray:
        """The reverse: nearest level of every continuous value.
        Example: cont 0.30 -> level 4 (u = 0.333). Used only if observe() gets an
        action that this agent did not produce itself."""
        cont = np.asarray(action["cont"], dtype=np.float32)
        lv = np.abs(cont[:, None] - self.level_u[None, :]).argmin(axis=1)
        return np.concatenate([np.asarray(action["disc"], dtype=np.int64), lv])

    def _tensor(self, x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    # ---------------------------------------------------------------------- act
    def act(self, obs: np.ndarray, deterministic: bool = False) -> dict:
        """Input : obs float32 (20,) on the 13-bus feeder (NEW 2026-12-07: was 15)
        Output: {"disc": int64 (3,), "cont": float32 (4,) on the level grid}
        Training (deterministic=False): with probability epsilon a random choice
        for every head, else the best option of every head.
        Evaluation (deterministic=True): always the best option of every head."""
        if not deterministic and self.rng.random() < self.epsilon():
            idx = np.array([self.rng.integers(n) for n in self.head_sizes], dtype=np.int64)
        else:
            with torch.no_grad():
                q_heads = self.q(self._tensor(obs).unsqueeze(0))     # list of (1, n_k)
            idx = np.array([int(q.argmax(dim=1).item()) for q in q_heads], dtype=np.int64)
        self._last_idx = idx
        return self.idx_to_action(idx)

    # ------------------------------------------------------------------ observe
    def observe(self, obs, action, r, r_vec, next_obs, terminated, truncated, info) -> None:
        """Stores one transition in the replay buffer. Example of one stored row:
            obs (20,), idx [20, 1, 0, 6, 3, 1, 0], r = w . r_vec = -1.42, next_obs (20,),
            mask = 1.0 (normal step or end of day) or 0.0 (power flow failed)"""
        idx = self._last_idx if self._last_idx is not None else self.action_to_idx(action)
        i = self.ptr
        self.buf_obs[i], self.buf_next[i] = obs, next_obs
        self.buf_idx[i] = idx
        self.buf_r[i] = float(np.dot(self.w, r_vec))             # weighted, NOT the env's sum(r_vec)
        self.buf_mask[i] = bootstrap_mask(terminated, truncated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.env_steps += 1
        self._last_idx = None

    def ready(self) -> bool:
        """True once the buffer holds enough transitions for one batch
        (then train.py calls update() after every environment step)."""
        return self.size >= max(self.batch_size, self.learn_starts)

    # ------------------------------------------------------------------- update
    def update(self) -> dict:
        """One gradient step on a random batch.
        Shapes (13-bus, batch 64):
            obs (64, 20), idx (64, 7), r (64,), next_obs (64, 20), mask (64,)
            Q(s, a)  = sum over the 7 heads of the chosen value       -> (64,)
            target y = r + gamma * mask * sum of the 7 head maxima     -> (64,)
            loss     = mean((Q - y)^2)                                 (as in the repo)
        Returns e.g. {"loss_q": 0.84, "q_mean": -21.3, "epsilon": 0.51}"""
        b = self.rng.integers(0, self.size, size=self.batch_size)
        obs, nxt = self._tensor(self.buf_obs[b]), self._tensor(self.buf_next[b])
        idx = torch.as_tensor(self.buf_idx[b], device=self.device)
        r, mask = self._tensor(self.buf_r[b]), self._tensor(self.buf_mask[b])

        q_heads = self.q(obs)
        q_sa = sum(q.gather(1, idx[:, k:k + 1]).squeeze(1) for k, q in enumerate(q_heads))
        with torch.no_grad():
            q_next = sum(q.max(dim=1).values for q in self.q_target(nxt))
            y = r + self.gamma * mask * q_next

        loss = torch.mean((q_sa - y) ** 2)
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optim.step()

        self.n_updates += 1
        if self.n_updates % self.copy_steps == 0:                   # copy every 500 updates
            self.q_target.load_state_dict(self.q.state_dict())
        return {"loss_q": float(loss.item()), "q_mean": float(q_sa.mean().item()),
                "epsilon": float(self.epsilon())}

    # ---------------------------------------------------------------- save/load
    def save(self, path: str) -> None:
        """Writes e.g. results/13/dqn/seed0/model.pt"""
        torch.save({"q": self.q.state_dict(), "head_sizes": self.head_sizes,
                    "levels": self.levels}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        assert ckpt["head_sizes"] == self.head_sizes, "saved model is for another feeder"
        self.q.load_state_dict(ckpt["q"])
        self.q_target.load_state_dict(ckpt["q"])


# =============================================================================
# SELF-TEST:  python -m agents.dqn_multihead
# =============================================================================
if __name__ == "__main__":
    import os
    import tempfile
    from common.spec import SPEC_13
    from common.agent_api import smoke_test_agent

    cfg = {"method": "dqn", "train": {"device": "cuda", "gamma": 0.95},
           "dqn": {"hidden": [120, 120], "lr": 0.0005, "levels": 7, "buffer_size": 5000,
                   "batch_size": 64, "target_copy_steps": 100, "eps_start": 1.0,
                   "eps_end": 0.02, "eps_decay_steps": 1500}}

    # 1) interface check
    agent = MultiHeadDQN(SPEC_13, cfg, seed=0)
    print("head sizes:", agent.head_sizes, "| levels:", np.round(agent.level_u, 3))
    print("example:", agent.idx_to_action(np.array([20, 1, 0, 6, 3, 1, 0])))
    smoke_test_agent(agent)

    # 2) learning check on a toy problem with a known best action:
    #    reward = -(number of heads that differ from the target choice); one step per episode
    target = np.array([20, 1, 0, 6, 3, 1, 0])
    agent = MultiHeadDQN(SPEC_13, cfg, seed=0)
    rng = np.random.default_rng(1)
    for step in range(3000):
        obs = rng.standard_normal(SPEC_13.obs_dim).astype(np.float32)
        a = agent.act(obs)
        wrong = int((agent.action_to_idx(a) != target).sum())
        agent.observe(obs, a, -float(wrong), None, obs, True, False, {})
        if agent.ready():
            logs = agent.update()
    greedy = agent.action_to_idx(agent.act(obs, deterministic=True))
    right = int((greedy == target).sum())
    print(f"toy problem: greedy choice {greedy.tolist()}, target {target.tolist()} "
          f"-> {right}/7 heads right, last loss {logs['loss_q']:.3f}")
    assert right >= 6, "DQN did not learn the toy problem"

    # 3) save -> load gives the same greedy action
    path = os.path.join(tempfile.mkdtemp(), "model.pt")
    agent.save(path)
    agent2 = MultiHeadDQN(SPEC_13, cfg, seed=5)
    agent2.load(path)
    a1, a2 = agent.act(obs, True), agent2.act(obs, True)
    assert np.array_equal(a1["disc"], a2["disc"]) and np.allclose(a1["cont"], a2["cont"])
    print("save/load: same greedy action OK")
    print("dqn_multihead.py self-test passed")
