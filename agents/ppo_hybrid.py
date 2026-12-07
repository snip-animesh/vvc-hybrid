"""
agents/ppo_hybrid.py — hybrid PPO, single- and multi-critic (Lu)
=================================================================
Proposal section 3 [Schulman 2017; Xu 2023]. On-policy: every update uses one
fresh rollout of rollout_steps transitions, several epochs, then throws it away.

POLICY  HybridActor (agents/networks.py) with a STATE-INDEPENDENT log-std:
        categorical head per discrete device, tanh-Gaussian head for set-points.
        log pi(a|s) = sum_k log pi_k(d_k|s) + log pi_c(c|s); the summed log-prob
        enters the clipped objective unchanged. The pre-tanh sample u is stored,
        so no atanh is needed (the tanh correction cancels in the ratio anyway).

CRITIC  MultiValueNet, a separate network from the actor:
            multi  (ppo_multi, ppo_noscale): V^(i)(s), 3 heads, one per term of r_vec
            single (ppo_single):             V(s), 1 head, on r_w = w . r_vec
        (single uses the weighted reward so it optimises the same objective as
        multi, the same choice as in agents/sac_hybrid.py).

ADVANTAGE  GAE(lambda) for every head. A step that ends a day (truncated)
        bootstraps from V(next_obs); a failed power flow (terminated) does not;
        the GAE sum is cut at both (see common/agent_api.bootstrap_mask).
            ppo_multi   : A = sum_i w_i (A^(i) - mean(A^(i))) / std(A^(i))     eq. (2)
                          std floored at 0.01 * max_j std(A^(j)), so a nearly
                          constant term (no voltage violations) is not blown up
            ppo_noscale : A = sum_i w_i A^(i), then standardised as a whole
            ppo_single  : A = A of r_w, standardised (standard PPO)
        Statistics are taken over the whole rollout, not per minibatch.
        update() logs adv_std_<i> = std(A^(i)) over the rollout, BEFORE the floor
        (one per critic head; = the sigma_i of eq. (2) for ppo_multi unless the
        floor 0.01 * max binds), so the per-term scaling can be inspected.

LOSS    -min(ratio * A, clip(ratio, 1 +/- clip) * A)
        + vf_coef * mean over heads of (V^(i) - return^(i))^2
        - ent_coef * (H_disc + H_gauss)    (H_gauss = entropy of the pre-tanh Gaussian)
        Gradient norm clipped at max_grad_norm (actor and critic together).

Settings come from cfg["ppo"] (configs/base.yaml): hidden, lr, rollout_steps,
epochs, minibatch, clip, gae_lambda, ent_coef, vf_coef, max_grad_norm.
Optional keys (defaults): log_std_init 0.0, adv_floor 0.01.

Self-test (run from the vvc-hybrid folder):
    python -m agents.ppo_hybrid
"""

import numpy as np
import torch
import torch.nn as nn

from common.spec import VVCSpec
from common.agent_api import BaseAgent, bootstrap_mask
from agents.networks import (HybridActor, MultiValueNet, method_options,
                             to_contract_action)


class HybridPPO(BaseAgent):

    def __init__(self, spec: VVCSpec, cfg: dict, seed: int = 0):
        super().__init__(spec, cfg, seed)                  # seed, device, gamma, rng
        p = cfg["ppo"]
        opts = method_options(cfg)
        assert opts["algo"] == "ppo", f"{self.method} is not a PPO method"
        self.multi = opts["critic"] == "multi"
        self.per_term_scale = bool(opts["per_term_scale"]) and self.multi
        self.w = np.asarray(opts["w"], dtype=np.float32)            # (3,)
        self.n_out = spec.n_obj if self.multi else 1

        self.rollout_steps = int(p.get("rollout_steps", 2048))
        self.epochs = int(p.get("epochs", 10))
        self.minibatch = int(p.get("minibatch", 256))
        self.clip = float(p.get("clip", 0.2))
        self.lam = float(p.get("gae_lambda", 0.95))
        self.ent_coef = float(p.get("ent_coef", 0.01))
        self.vf_coef = float(p.get("vf_coef", 0.5))
        self.max_grad_norm = float(p.get("max_grad_norm", 0.5))
        self.adv_floor = float(p.get("adv_floor", 0.01))
        hidden = p.get("hidden", [256, 256])

        # ---- networks: own actor + own critic (no shared weights) ----
        self.actor = HybridActor.from_spec(spec, hidden=hidden, state_dependent_std=False,
                                           log_std_init=float(p.get("log_std_init", 0.0))
                                           ).to(self.device)
        self.critic = MultiValueNet(spec.obs_dim, self.n_out, hidden=hidden).to(self.device)
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optim = torch.optim.Adam(self.params, lr=float(p.get("lr", 0.0003)), eps=1e-5)

        # ---- rollout buffer (numpy, CPU), cleared after every update ----
        n = self.rollout_steps
        self.buf_obs = np.zeros((n, spec.obs_dim), dtype=np.float32)
        self.buf_next = np.zeros((n, spec.obs_dim), dtype=np.float32)
        self.buf_disc = np.zeros((n, spec.n_disc), dtype=np.int64)
        self.buf_u = np.zeros((n, spec.cont_dim), dtype=np.float32)    # pre-tanh sample
        self.buf_logp = np.zeros(n, dtype=np.float32)
        self.buf_rvec = np.zeros((n, spec.n_obj), dtype=np.float32)
        self.buf_mask = np.zeros(n, dtype=np.float32)                  # 0 = power flow failed
        self.buf_done = np.zeros(n, dtype=np.float32)                  # 1 = episode ended here
        self.ptr = 0
        self._last = None          # (action dict, disc, u, logp) of the last act()

    # ------------------------------------------------------------------ helpers
    def _tensor(self, x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    # ---------------------------------------------------------------------- act
    def act(self, obs: np.ndarray, deterministic: bool = False) -> dict:
        """Training: a sample of the policy. Evaluation: argmax heads, tanh(mean).
        The pre-tanh value u and log pi of the returned action are kept in
        self._last for observe()."""
        with torch.no_grad():
            dist = self.actor.dist(self._tensor(obs).unsqueeze(0))
            if deterministic:
                disc, _ = dist.mode()
                u = dist.mean
            else:
                disc, u = dist.sample()
            logp = dist.log_prob(disc, u)
        action = to_contract_action(disc, torch.tanh(u))
        self._last = (action, disc[0].cpu().numpy(), u[0].cpu().numpy(), float(logp.item()))
        return action

    def _recover(self, obs, action):
        """(disc, u, logp) of an action this agent did not just produce."""
        disc = np.asarray(action["disc"], dtype=np.int64)
        c = np.clip(np.asarray(action["cont"], dtype=np.float32), -0.999999, 0.999999)
        u = np.arctanh(c).astype(np.float32)
        with torch.no_grad():
            dist = self.actor.dist(self._tensor(obs).unsqueeze(0))
            logp = dist.log_prob(torch.as_tensor(disc, device=self.device).unsqueeze(0),
                                 self._tensor(u).unsqueeze(0))
        return disc, u, float(logp.item())

    # ------------------------------------------------------------------ observe
    def observe(self, obs, action, r, r_vec, next_obs, terminated, truncated, info) -> None:
        if self._last is not None and self._last[0] is action:
            _, disc, u, logp = self._last
        else:
            disc, u, logp = self._recover(obs, action)
        self._last = None
        i = self.ptr
        self.buf_obs[i], self.buf_next[i] = obs, next_obs
        self.buf_disc[i], self.buf_u[i], self.buf_logp[i] = disc, u, logp
        self.buf_rvec[i] = r_vec
        self.buf_mask[i] = bootstrap_mask(terminated, truncated)
        self.buf_done[i] = float(terminated or truncated)
        self.ptr += 1

    def ready(self) -> bool:
        """True when the rollout buffer is full (rollout_steps transitions)."""
        return self.ptr >= self.rollout_steps

    # --------------------------------------------------------------- advantages
    def _gae(self, rew, v, v_next):
        """GAE for every head. rew, v, v_next: (n, H). Returns (adv, returns) (n, H).
        delta_t = r_t + gamma * mask_t * V(s'_t) - V(s_t)
        A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
        The last step of the buffer is cut as well (its V(s') is used, so nothing
        is lost when a rollout ends in the middle of a day)."""
        n = len(rew)
        mask, done = self.buf_mask[:n, None], self.buf_done[:n, None]
        delta = rew + self.gamma * mask * v_next - v
        adv = np.zeros_like(rew)
        last = np.zeros(rew.shape[1], dtype=np.float32)
        for t in reversed(range(n)):
            cont = 0.0 if (t == n - 1 or done[t, 0] > 0) else 1.0
            last = delta[t] + self.gamma * self.lam * cont * last
            adv[t] = last
        return adv, adv + v

    def _combine(self, adv: np.ndarray) -> np.ndarray:
        """Per-head advantages (n, H) -> one advantage (n,), see module doc."""
        if self.per_term_scale:                                     # ppo_multi, eq. (2)
            mu, sd = adv.mean(0), adv.std(0)
            sd = np.maximum(sd, max(self.adv_floor * float(sd.max()), 1e-8))
            return ((adv - mu) / sd * self.w).sum(1)
        a = (adv * self.w).sum(1) if self.multi else adv[:, 0]       # noscale / single
        return (a - a.mean()) / (a.std() + 1e-8)

    # ------------------------------------------------------------------- update
    def update(self) -> dict:
        n = self.ptr
        obs, nxt = self._tensor(self.buf_obs[:n]), self._tensor(self.buf_next[:n])
        with torch.no_grad():
            v = self.critic(obs).cpu().numpy()
            v_next = self.critic(nxt).cpu().numpy()
        rvec = self.buf_rvec[:n]
        rew = rvec if self.multi else (rvec * self.w).sum(1, keepdims=True)
        adv_heads, ret = self._gae(rew.astype(np.float32), v, v_next)
        adv = self._combine(adv_heads)
        adv_std = adv_heads.std(0)                                  # per-term sigma, before the floor

        disc = torch.as_tensor(self.buf_disc[:n], device=self.device)
        u, logp_old = self._tensor(self.buf_u[:n]), self._tensor(self.buf_logp[:n])
        adv_t, ret_t = self._tensor(adv), self._tensor(ret)

        stats = {"loss_pi": [], "loss_v": [], "entropy_disc": [], "entropy_cont": [],
                 "approx_kl": [], "clip_frac": []}
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, self.minibatch):
                mb = torch.as_tensor(perm[start:start + self.minibatch], device=self.device)
                dist = self.actor.dist(obs[mb])
                logp = dist.log_prob(disc[mb], u[mb])
                log_ratio = logp - logp_old[mb]
                ratio = log_ratio.exp()
                a = adv_t[mb]
                loss_pi = -torch.min(ratio * a,
                                     ratio.clamp(1 - self.clip, 1 + self.clip) * a).mean()
                loss_v = ((self.critic(obs[mb]) - ret_t[mb]) ** 2).mean()
                ent_d, ent_c = dist.entropy_disc().mean(), dist.entropy_cont_gaussian().mean()
                loss = loss_pi + self.vf_coef * loss_v - self.ent_coef * (ent_d + ent_c)

                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
                self.optim.step()

                with torch.no_grad():
                    stats["loss_pi"].append(loss_pi.item())
                    stats["loss_v"].append(loss_v.item())
                    stats["entropy_disc"].append(ent_d.item())
                    stats["entropy_cont"].append(ent_c.item())
                    stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > self.clip).float().mean().item())

        self.ptr = 0                                                # on-policy: drop the rollout
        self._last = None
        self.n_updates += 1
        logs = {k: float(np.mean(v)) for k, v in stats.items()}
        logs["log_std_mean"] = float(self.actor.log_std.mean().item())
        logs["v_mean"] = float(v.mean())
        for i, sd in enumerate(adv_std):                            # 2026-12-06: per-term sigma
            logs[f"adv_std_{i}"] = float(sd)
        return logs

    # ---------------------------------------------------------------- save/load
    def save(self, path: str) -> None:
        """Writes e.g. results/13/ppo_multi/seed0/model.pt"""
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "method": self.method, "disc_dims": list(self.spec.disc_dims),
                    "cont_dim": self.spec.cont_dim}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        assert ckpt["disc_dims"] == list(self.spec.disc_dims) and ckpt["cont_dim"] == self.spec.cont_dim, \
            "saved model is for another feeder"
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])


# =============================================================================
# SELF-TEST:  python -m agents.ppo_hybrid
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

    # 1) interface on both feeders, every variant
    for method in ("ppo_multi", "ppo_single", "ppo_noscale", "ppo_multi_w3-0.25"):
        for spec in (SPEC_13, SPEC_123):
            c = copy.deepcopy(cfg)
            c["method"] = method
            agent = HybridPPO(spec, c, seed=0)
            smoke_test_agent(agent)
        print(f"  {method}: critic heads {agent.n_out}, w {agent.w.tolist()}, "
              f"per-term scale {agent.per_term_scale}")

    # 2) GAE by hand: 3 steps, one head, gamma 0.5, lambda 1, day ends at step 1
    c = copy.deepcopy(cfg)
    c["method"] = "ppo_single"
    agent = HybridPPO(SPEC_13, c, seed=0)
    agent.gamma, agent.lam, agent.ptr = 0.5, 1.0, 3
    agent.buf_mask[:3], agent.buf_done[:3] = 1.0, [0.0, 1.0, 0.0]
    rew = np.array([[1.0], [2.0], [4.0]], dtype=np.float32)
    v = np.zeros((3, 1), dtype=np.float32)
    v_next = np.array([[0.0], [10.0], [0.0]], dtype=np.float32)
    adv, _ = agent._gae(rew, v, v_next)
    # step 1: 2 + 0.5*10 = 7 (truncated: bootstrap, then cut); step 0: 1 + 0.5*7 = 4.5; step 2: 4
    assert np.allclose(adv[:, 0], [4.5, 7.0, 4.0]), adv[:, 0]
    print("GAE with truncation by hand: OK")

    # 3) one full rollout + update on the mock env
    c = copy.deepcopy(cfg)
    c["method"] = "ppo_multi"
    agent, env = HybridPPO(SPEC_13, c, seed=0), MockVVCEnv("13")
    obs, _ = env.reset(seed=0)
    t0 = time.time()
    while True:
        a = agent.act(obs)
        nxt, r, term, trunc, info = env.step(a)
        agent.observe(obs, a, r, info["r_vec"], nxt, term, trunc, info)
        obs = env.reset()[0] if (term or trunc) else nxt
        if agent.ready():
            logs = agent.update()
            break
    assert agent.ptr == 0 and all(isinstance(v, float) for v in logs.values())
    print(f"rollout + update OK ({time.time() - t0:.1f} s):",
          {k: round(v, 4) for k, v in logs.items()})
    print("ppo_hybrid.py self-test passed (learning check: pytest tests/test_agents.py)")
