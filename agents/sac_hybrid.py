"""
agents/sac_hybrid.py — hybrid SAC, single- and multi-critic (Lu)
=================================================================
Proposal section 3 [Haarnoja 2018; Delalleau 2019; Fan 2019; Xu 2023], with the
details agreed with Lu on 2026-11-30:

POLICY  factorised HybridActor (agents/networks.py): categorical head per discrete
        device, tanh-Gaussian head for all set-points, log-std from the network.

CRITIC  TwinHybridQ, ADDITIVE over discrete devices: Q(s,d,c) = sum_k Q_k(s,c)[d_k],
        so every expectation over the discrete policy is exact:
            E_d[Q(s,d,c)] = sum_k sum_j pi_k(j|s) Q_k(s,c)[j]
        Heads of the critic (per twin):
            multi  (sac_multi, sac_noscale): 3 reward heads Q^(i), one per term of
                   r_vec (cost, switch, volt), + 1 ENTROPY head Q^H  -> 4 outputs
            single (sac_single):             1 head, soft Q of r_w   -> 1 output
        with the weighted scalar reward r_w = sum_i w_i r^(i) (w from configs,
        w3 overridden by a "_w3-<v>" method suffix), so single and multi optimise
        the same objective and the ablation compares only the critic structure.

ENTROPY bonus of one state, the same for every variant:
            b(s) = alpha_d * H_d(s) - alpha_c * log pi_c(c|s)       (c ~ pi_c, one sample)
        H_d is the exact discrete entropy (sum over devices). Separate temperatures
        alpha_d (discrete) and alpha_c (continuous), each tuned automatically:
            discrete target   = target_entropy_disc_ratio * sum_k log(n_k)
            continuous target = -cont_dim
        The bonus enters ONCE:
            single: standard soft backup in its only head
            multi : reward heads fit plain returns of r^(i); the entropy head
                    Q^H fits the discounted FUTURE bonus (soft backup of b only).

TARGETS (mask = 0 only if the power flow failed, see agent_api.bootstrap_mask;
         V' = per-head min over the twin target critics of E_{d'}[Q'(s', d', c')],
         c' ~ pi(.|s')):
        single : y   = r_w   + gamma * mask * (V'      + b(s'))
        multi  : y_i = r^(i) + gamma * mask *  V'_i                   i = 1..3
                 y_H =         gamma * mask * (V'_H    + b(s'))

ACTOR maximises (per-head min of the twin critics, exact over d, c re-parameterised)
        single : J = E_d[Q]                                   + b(s)
        multi  : J = sum_i w_i E_d[Q^(i)] / sigma_i + E_d[Q^H] + b(s)
        sigma_i = EMA (sigma_ema) of the batch std of E_d[Q^(i)], floored at
                  0.01 * max_j sigma_j; sigma_i = 1 when per_term_scale is false
                  (sac_noscale) or for the single critic.

Settings come from cfg["sac"] (configs/base.yaml): hidden, lr, buffer_size,
batch_size, tau, warmup_steps (uniform random actions before learning starts),
updates_per_step, target_entropy_disc_ratio, sigma_ema. Optional keys (defaults):
alpha_init 1.0, sigma_floor 0.01.

Self-test (run from the vvc-hybrid folder):
    python -m agents.sac_hybrid
"""

import numpy as np
import torch
import torch.nn.functional as F

from common.spec import VVCSpec, random_action
from common.agent_api import BaseAgent, bootstrap_mask
from agents.networks import (HybridActor, TwinHybridQ, HybridQNet, method_options,
                             to_contract_action)


class HybridSAC(BaseAgent):

    def __init__(self, spec: VVCSpec, cfg: dict, seed: int = 0):
        super().__init__(spec, cfg, seed)                  # seed, device, gamma, rng
        s = cfg["sac"]
        opts = method_options(cfg)
        assert opts["algo"] == "sac", f"{self.method} is not a SAC method"
        self.multi = opts["critic"] == "multi"
        self.per_term_scale = bool(opts["per_term_scale"]) and self.multi
        self.w = np.asarray(opts["w"], dtype=np.float32)            # (3,)
        self.n_rew = spec.n_obj if self.multi else 1                 # reward heads
        self.n_out = self.n_rew + (1 if self.multi else 0)           # + entropy head
        self.H_IDX = self.n_rew                                      # entropy head (multi)

        self.batch_size = int(s.get("batch_size", 256))
        self.tau = float(s.get("tau", 0.005))
        self.warmup = int(s.get("warmup_steps", 2000))
        self.updates_per_step = int(s.get("updates_per_step", 1))
        self.sigma_ema = float(s.get("sigma_ema", 0.99))
        self.sigma_floor = float(s.get("sigma_floor", 0.01))
        lr = float(s.get("lr", 0.0003))
        hidden = s.get("hidden", [256, 256])

        # ---- networks ----
        self.actor = HybridActor.from_spec(spec, hidden=hidden,
                                           state_dependent_std=True).to(self.device)
        self.critic = TwinHybridQ.from_spec(spec, self.n_out, hidden=hidden).to(self.device)
        self.critic_targ = TwinHybridQ.from_spec(spec, self.n_out, hidden=hidden).to(self.device)
        self.critic_targ.load_state_dict(self.critic.state_dict())
        for p in self.critic_targ.parameters():
            p.requires_grad_(False)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)

        # ---- temperatures (log-space), separate for discrete and continuous ----
        a0 = float(np.log(s.get("alpha_init", 1.0)))
        self.log_alpha_d = torch.tensor(a0, device=self.device, requires_grad=True)
        self.log_alpha_c = torch.tensor(a0, device=self.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha_d, self.log_alpha_c], lr=lr)
        self.target_ent_d = float(s.get("target_entropy_disc_ratio", 0.5)
                                  * np.sum(np.log(spec.disc_dims)))
        self.target_ent_c = -float(spec.cont_dim)

        # ---- per-term scale sigma_i (multi only) ----
        self.sigma = np.ones(spec.n_obj, dtype=np.float32)
        self.sigma_init = False

        # ---- replay buffer (numpy, CPU) ----
        n = int(s.get("buffer_size", 100000))
        self.buf_obs = np.zeros((n, spec.obs_dim), dtype=np.float32)
        self.buf_next = np.zeros((n, spec.obs_dim), dtype=np.float32)
        self.buf_disc = np.zeros((n, spec.n_disc), dtype=np.int64)
        self.buf_cont = np.zeros((n, spec.cont_dim), dtype=np.float32)
        self.buf_rvec = np.zeros((n, spec.n_obj), dtype=np.float32)
        self.buf_mask = np.zeros(n, dtype=np.float32)
        self.capacity, self.ptr, self.size = n, 0, 0
        self.env_steps = 0

    # ------------------------------------------------------------------ helpers
    def _tensor(self, x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    @property
    def alpha_d(self) -> torch.Tensor:
        return self.log_alpha_d.exp()

    @property
    def alpha_c(self) -> torch.Tensor:
        return self.log_alpha_c.exp()

    def _bonus(self, dist, logp_c) -> torch.Tensor:
        """b(s) = alpha_d * H_d(s) - alpha_c * log pi_c(c|s), shape (B,)."""
        return self.alpha_d.detach() * dist.entropy_disc() - self.alpha_c.detach() * logp_c

    def _min_expected(self, critic, obs, cont, probs) -> torch.Tensor:
        """Per-head min over the twins of the exact expectation over d, (B, n_out)."""
        h1, h2 = critic(obs, cont)
        return torch.min(HybridQNet.expected(h1, probs), HybridQNet.expected(h2, probs))

    # ---------------------------------------------------------------------- act
    def act(self, obs: np.ndarray, deterministic: bool = False) -> dict:
        """Training: uniform random action during warmup, then a policy sample.
        Evaluation: argmax of every categorical head, tanh(mean)."""
        if not deterministic and self.env_steps < self.warmup:
            return random_action(self.spec, self.rng)
        with torch.no_grad():
            dist = self.actor.dist(self._tensor(obs).unsqueeze(0))
            if deterministic:
                disc, cont = dist.mode()
            else:
                disc, u = dist.sample()
                cont = torch.tanh(u)
        return to_contract_action(disc, cont)

    # ------------------------------------------------------------------ observe
    def observe(self, obs, action, r, r_vec, next_obs, terminated, truncated, info) -> None:
        """Stores (obs, disc, cont, r_vec, next_obs, mask). The scalar r of the env
        is not stored: single critic uses r_w = w . r_vec (see the module doc)."""
        i = self.ptr
        self.buf_obs[i], self.buf_next[i] = obs, next_obs
        self.buf_disc[i] = action["disc"]
        self.buf_cont[i] = action["cont"]
        self.buf_rvec[i] = r_vec
        self.buf_mask[i] = bootstrap_mask(terminated, truncated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.env_steps += 1

    def ready(self) -> bool:
        """True once the buffer holds warmup_steps transitions (and >= one batch)."""
        return self.size >= max(self.warmup, self.batch_size)

    # ------------------------------------------------------------------- update
    def update(self) -> dict:
        logs = {}
        for _ in range(self.updates_per_step):
            logs = self._update_once()
        self.n_updates += 1
        return logs

    def _update_once(self) -> dict:
        b = self.rng.integers(0, self.size, size=self.batch_size)
        obs, nxt = self._tensor(self.buf_obs[b]), self._tensor(self.buf_next[b])
        disc = torch.as_tensor(self.buf_disc[b], device=self.device)
        cont = self._tensor(self.buf_cont[b])
        r_vec, mask = self._tensor(self.buf_rvec[b]), self._tensor(self.buf_mask[b])
        w = self._tensor(self.w)
        gm = (self.gamma * mask).unsqueeze(1)                         # (B, 1)

        # ======================= critic =======================
        with torch.no_grad():
            nd = self.actor.dist(nxt)
            c2, _, logp_c2 = nd.rsample_cont()
            v_next = self._min_expected(self.critic_targ, nxt, c2, nd.probs())   # (B, n_out)
            b_next = self._bonus(nd, logp_c2).unsqueeze(1)                       # (B, 1)
            if self.multi:
                y = torch.cat([r_vec + gm * v_next[:, :self.n_rew],
                               gm * (v_next[:, self.H_IDX:] + b_next)], dim=1)   # (B, 4)
            else:
                r_w = (r_vec * w).sum(1, keepdim=True)
                y = r_w + gm * (v_next + b_next)                                 # (B, 1)
        h1, h2 = self.critic(obs, cont)
        q1, q2 = HybridQNet.taken(h1, disc), HybridQNet.taken(h2, disc)
        loss_q = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad()
        loss_q.backward()
        self.opt_critic.step()

        # ======================= actor ========================
        dist = self.actor.dist(obs)
        a, _, logp_c = dist.rsample_cont()
        q_exp = self._min_expected(self.critic, obs, a, dist.probs())            # (B, n_out)
        if self.multi:
            q_terms = q_exp[:, :self.n_rew]
            if self.per_term_scale:
                self._update_sigma(q_terms.detach())
            sig = self._tensor(self.sigma)
            j_rew = (w * q_terms / sig).sum(1) + q_exp[:, self.H_IDX]
        else:
            j_rew = q_exp[:, 0]
        ent_d = dist.entropy_disc()
        loss_actor = -(j_rew + self._bonus(dist, logp_c)).mean()
        self.opt_actor.zero_grad()
        loss_actor.backward()
        self.opt_actor.step()

        # ===================== temperatures ===================
        loss_alpha = (self.log_alpha_d * (ent_d.detach() - self.target_ent_d).mean()
                      - self.log_alpha_c * (logp_c.detach() + self.target_ent_c).mean())
        self.opt_alpha.zero_grad()
        loss_alpha.backward()
        self.opt_alpha.step()

        # ===================== target nets ====================
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_targ.parameters()):
                pt.mul_(1.0 - self.tau).add_(p, alpha=self.tau)

        logs = {"loss_q": float(loss_q.item()), "loss_actor": float(loss_actor.item()),
                "alpha_disc": float(self.alpha_d.item()), "alpha_cont": float(self.alpha_c.item()),
                "entropy_disc": float(ent_d.mean().item()), "logp_cont": float(logp_c.mean().item()),
                "q_mean": float(q1[:, :self.n_rew].mean().item())}
        if self.multi:
            logs["q_entropy"] = float(q1[:, self.H_IDX].mean().item())
            for i in range(self.n_rew):
                logs[f"sigma_{i}"] = float(self.sigma[i])
        return logs

    def _update_sigma(self, q_terms: torch.Tensor) -> None:
        """sigma_i <- EMA of the batch std of E_d[Q^(i)], floored at
        sigma_floor * max_j sigma_j so a near-constant term (no violations yet)
        does not blow up its noise."""
        std = q_terms.std(dim=0).cpu().numpy().astype(np.float32)
        if not self.sigma_init:
            self.sigma, self.sigma_init = std, True
        else:
            self.sigma = self.sigma_ema * self.sigma + (1.0 - self.sigma_ema) * std
        self.sigma = np.maximum(self.sigma, max(self.sigma_floor * float(self.sigma.max()), 1e-8))

    # ---------------------------------------------------------------- save/load
    def save(self, path: str) -> None:
        """Writes e.g. results/13/sac_multi/seed0/model.pt"""
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "log_alpha_d": float(self.log_alpha_d.item()),
                    "log_alpha_c": float(self.log_alpha_c.item()),
                    "sigma": self.sigma.tolist(), "method": self.method,
                    "disc_dims": list(self.spec.disc_dims), "cont_dim": self.spec.cont_dim}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        assert ckpt["disc_dims"] == list(self.spec.disc_dims) and ckpt["cont_dim"] == self.spec.cont_dim, \
            "saved model is for another feeder"
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_targ.load_state_dict(ckpt["critic"])
        with torch.no_grad():
            self.log_alpha_d.fill_(ckpt["log_alpha_d"])
            self.log_alpha_c.fill_(ckpt["log_alpha_c"])
        self.sigma = np.asarray(ckpt["sigma"], dtype=np.float32)
        self.sigma_init = True


# =============================================================================
# SELF-TEST:  python -m agents.sac_hybrid
# =============================================================================
if __name__ == "__main__":
    import copy
    import time

    from common.spec import SPEC_13, SPEC_123
    from common.agent_api import smoke_test_agent
    from envs.mock_env import MockVVCEnv
    from envs.vvc_der_env import load_config

    cfg = load_config()
    if not torch.cuda.is_available():
        cfg["train"]["device"] = "cpu"

    # 1) interface on both feeders, every variant; heads and weights
    for method in ("sac_multi", "sac_single", "sac_noscale", "sac_multi_w3-4"):
        for spec in (SPEC_13, SPEC_123):
            c = copy.deepcopy(cfg)
            c["method"] = method
            agent = HybridSAC(spec, c, seed=0)
            smoke_test_agent(agent)
        print(f"  {method}: critic outputs {agent.n_out}, w {agent.w.tolist()}, "
              f"per-term scale {agent.per_term_scale}")

    # 2) update() runs and returns floats (small warmup so it starts at once)
    c = copy.deepcopy(cfg)
    c["method"] = "sac_multi"
    c["sac"].update(warmup_steps=64, batch_size=64)
    agent, env = HybridSAC(SPEC_13, c, seed=0), MockVVCEnv("13")
    obs, _ = env.reset(seed=0)
    t0 = time.time()
    for k in range(200):
        a = agent.act(obs)
        nxt, r, term, trunc, info = env.step(a)
        agent.observe(obs, a, r, info["r_vec"], nxt, term, trunc, info)
        if agent.ready():
            logs = agent.update()
        obs = env.reset()[0] if (term or trunc) else nxt
    assert all(isinstance(v, float) for v in logs.values())
    print(f"update OK ({1000 * (time.time() - t0) / 200:.1f} ms/step):",
          {k: round(v, 3) for k, v in logs.items()})
    print("sac_hybrid.py self-test passed (learning check: pytest tests/test_agents.py)")
