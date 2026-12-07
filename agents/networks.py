"""
agents/networks.py — the neural networks of hybrid PPO and hybrid SAC (Lu)
==========================================================================
Follows the proposal (section 3, Figure 2). No training logic lives here, only
networks and the action distribution; agents/ppo_hybrid.py and
agents/sac_hybrid.py build their own copies (no weights are shared).

  HybridActor     factorised policy  pi(d, c | s) = prod_k pi_k(d_k | s) * pi_c(c | s)
                  * one categorical head per discrete device (taps 0..32, caps 0/1)
                  * one tanh-squashed Gaussian head for all continuous set-points
                  -> log pi(a|s) = sum_k log pi_k(d_k|s) + log pi_c(c|s)
  HybridDist      the distribution the actor returns (sample, log-prob, entropy, mode)
  MultiValueNet   PPO critic  V(s) with n_out heads (3 = multi-critic, 1 = single)
  HybridQNet      SAC critic, ADDITIVE over discrete devices (decided with Lu):
                      Q(s, d, c) = sum_k Q_k(s, c)[d_k]
                  input obs || cont; for every objective and every device it outputs
                  the value of each option, so the expectation over the discrete
                  policy is exact (no sampling, no Gumbel-softmax):
                      E_{d~pi}[Q(s, d, c)] = sum_k sum_j pi_k(j|s) * Q_k(s, c)[j]
                  Same additive assumption as the DQN baseline, so the critics of
                  the two methods are equally expressive. Limitation: interactions
                  BETWEEN discrete devices (tap x capacitor) are not represented;
                  interactions with the state and with continuous actions are.
  TwinHybridQ     two HybridQNet (clipped double-Q of SAC).

Shapes on the 13-bus feeder (spec.disc_dims = (33, 2, 2), cont_dim 4, obs_dim 20;
NEW 2026-12-07: obs_dim was 15 before the voltages were added):
    actor.dist(obs)       logits (B, 33) (B, 2) (B, 2); mean / log_std (B, 4)
    MultiValueNet(obs)    (B, 3)                        multi; (B, 1) single
    HybridQNet(obs, cont) [(B, 3, 33), (B, 3, 2), (B, 3, 2)]   (3 objectives x options)
    q_taken / q_expected  (B, 3)

Choices not fixed by the proposal (defaults, change through the constructors):
    * ReLU MLP, orthogonal init (gain sqrt 2), output layers of the actor gain 0.01
      so the first policy is close to uniform / zero-mean.
    * PPO: log_std is a free parameter per set-point (state-independent).
      SAC: log_std is a network output, squashed into [-5, 2].
    * deterministic action: argmax of every categorical head, tanh(mean).

Everything here is torch; turning a sampled action into the contract dict is done
with to_contract_action() (numpy, on the CPU), see common/agent_api.py.

Self-test (run from the vvc-hybrid folder):
    python -m agents.networks
"""

import math
import re
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from common.spec import VVCSpec, make_action
from agents import base_method

LOG_2 = math.log(2.0)
HIDDEN_GAIN = math.sqrt(2.0)          # orthogonal-init gain for ReLU layers


# =============================================================================
# 1. SMALL HELPERS
# =============================================================================
def init_linear(layer: nn.Linear, gain: float) -> nn.Linear:
    """Orthogonal weights with the given gain, zero bias."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(in_dim: int, hidden: Sequence[int]) -> Tuple[nn.Sequential, int]:
    """ReLU trunk. Example: mlp(20, [256, 256]) -> (20 -> 256 -> 256, 256)."""
    layers, last = [], int(in_dim)
    for h in hidden:
        layers += [init_linear(nn.Linear(last, int(h)), HIDDEN_GAIN), nn.ReLU()]
        last = int(h)
    return nn.Sequential(*layers), last


def tanh_log_det(u: torch.Tensor) -> torch.Tensor:
    """log(1 - tanh(u)^2), element-wise, numerically stable for large |u|.
    Used for the change of variables a = tanh(u):
        log p(a) = log N(u) - log(1 - tanh(u)^2)"""
    return 2.0 * (LOG_2 - u - F.softplus(-2.0 * u))


def method_options(cfg: dict) -> dict:
    """The variant of cfg["method"], with the suffixes understood:
        "_loss"     -> nothing here (the env switches the reward, see envs/__init__.py)
        "_w3-<v>"   -> voltage weight w[2] = v
    Example: cfg["method"] = "sac_multi_w3-4"
        -> {"algo": "sac", "critic": "multi", "per_term_scale": True,
            "base": "sac_multi", "w": [1.0, 0.5, 4.0]}"""
    method = cfg["method"]
    base = base_method(method)
    opts = dict(cfg["methods"][base])
    opts.setdefault("critic", "multi")
    opts.setdefault("per_term_scale", False)
    w = [float(x) for x in cfg.get("train", {}).get("w", [1.0, 1.0, 1.0])]
    m = re.search(r"_w3-([0-9.]+)", method)
    if m:
        w[2] = float(m.group(1))
    opts.update(base=base, w=w)
    return opts


def critic_outputs(spec: VVCSpec, cfg: dict) -> int:
    """Number of REWARD heads of the critic for the current method:
    critic "multi" -> spec.n_obj (3), "single" -> 1.
    Example: cfg["method"] = "sac_single" -> 1"""
    return spec.n_obj if method_options(cfg)["critic"] == "multi" else 1


def to_contract_action(disc: torch.Tensor, cont: torch.Tensor) -> dict:
    """ONE sampled action (shapes (n_disc,) / (cont_dim,) or with a batch dim of 1)
    -> the contract dict {"disc": int64, "cont": float32 in [-1, 1]}."""
    d = disc.detach().reshape(-1).to("cpu", torch.int64).numpy()
    c = cont.detach().reshape(-1).clamp(-1.0, 1.0).to("cpu", torch.float32).numpy()
    return make_action(d, c)


# =============================================================================
# 2. THE HYBRID ACTION DISTRIBUTION
# =============================================================================
class HybridDist:
    """Independent categoricals (one per discrete device) and a diagonal Gaussian
    over the PRE-tanh continuous values u; the action is a = tanh(u).

    Batch shapes: logits[k] (B, n_k), mean / log_std (B, cont_dim).

    PPO keeps the pre-tanh sample u in its rollout and calls log_prob(d, u) later
    (atanh of a stored a would be unstable near +/-1). The tanh correction is the
    same in the old and new log-probability, so it cancels in the PPO ratio.
    """

    def __init__(self, logits: List[torch.Tensor], mean: torch.Tensor, log_std: torch.Tensor):
        self.logits = logits
        self.cats = [Categorical(logits=l) for l in logits]
        self.mean = mean
        self.log_std = log_std
        self.normal = Normal(mean, log_std.exp())

    # ------------------------------------------------------------- sampling
    def sample(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """No gradient. Returns (disc (B, n_disc) int64, u (B, cont_dim)).
        The continuous action is tanh(u)."""
        with torch.no_grad():
            disc = torch.stack([c.sample() for c in self.cats], dim=-1)
            u = self.normal.sample()
        return disc, u

    def rsample_cont(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-parameterised continuous sample (SAC actor / target).
        Returns (a = tanh(u), u, log pi_c(a|s) of shape (B,))."""
        u = self.normal.rsample()
        return torch.tanh(u), u, self.log_prob_cont(u)

    def mode(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministic action: (argmax of every head, tanh(mean))."""
        disc = torch.stack([l.argmax(dim=-1) for l in self.logits], dim=-1)
        return disc, torch.tanh(self.mean)

    # ---------------------------------------------------------- log-probs
    def log_prob_disc(self, disc: torch.Tensor) -> torch.Tensor:
        """sum_k log pi_k(d_k|s), shape (B,). disc: (B, n_disc) int64."""
        return sum(c.log_prob(disc[..., k]) for k, c in enumerate(self.cats))

    def log_prob_cont(self, u: torch.Tensor) -> torch.Tensor:
        """log pi_c(tanh(u)|s) with the tanh correction, shape (B,)."""
        return (self.normal.log_prob(u) - tanh_log_det(u)).sum(dim=-1)

    def log_prob(self, disc: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """log pi(a|s) = discrete part + continuous part, shape (B,)."""
        return self.log_prob_disc(disc) + self.log_prob_cont(u)

    # ------------------------------------------- exact discrete quantities
    def probs(self) -> List[torch.Tensor]:
        """pi_k(.|s) for every head, list of (B, n_k)."""
        return [F.softmax(l, dim=-1) for l in self.logits]

    def log_probs(self) -> List[torch.Tensor]:
        """log pi_k(.|s) for every head, list of (B, n_k)."""
        return [F.log_softmax(l, dim=-1) for l in self.logits]

    def entropy_disc(self) -> torch.Tensor:
        """Exact entropy of the discrete part, summed over devices, shape (B,)."""
        return sum(c.entropy() for c in self.cats)

    def entropy_cont_gaussian(self) -> torch.Tensor:
        """Entropy of the PRE-tanh Gaussian, summed, shape (B,). The squashed
        entropy has no closed form; this is the usual PPO entropy bonus."""
        return self.normal.entropy().sum(dim=-1)


# =============================================================================
# 3. THE ACTOR (separate copy per method)
# =============================================================================
class HybridActor(nn.Module):
    """MLP trunk -> categorical logits for every discrete device + Gaussian head.

    state_dependent_std = False (PPO): log_std is one learnable number per
        set-point, starting at log_std_init.
    state_dependent_std = True  (SAC): log_std comes from the network and is
        squashed into [log_std_min, log_std_max] (starts near their middle, -1.5).

    Example (13-bus, hidden [256, 256]): 20 -> 256 -> 256 -> logits 37 (33+2+2),
    mean 4, log_std 4.
    """

    def __init__(self, obs_dim: int, disc_dims: Sequence[int], cont_dim: int,
                 hidden: Sequence[int] = (256, 256), state_dependent_std: bool = True,
                 log_std_init: float = 0.0, log_std_min: float = -5.0,
                 log_std_max: float = 2.0):
        super().__init__()
        self.disc_dims = [int(n) for n in disc_dims]
        self.cont_dim = int(cont_dim)
        self.state_dependent_std = bool(state_dependent_std)
        self.log_std_min, self.log_std_max = float(log_std_min), float(log_std_max)

        self.trunk, last = mlp(obs_dim, hidden)
        self.logits_head = init_linear(nn.Linear(last, sum(self.disc_dims)), 0.01)
        self.mean_head = init_linear(nn.Linear(last, self.cont_dim), 0.01)
        if self.state_dependent_std:
            self.log_std_head = init_linear(nn.Linear(last, self.cont_dim), 0.01)
        else:
            self.log_std = nn.Parameter(torch.full((self.cont_dim,), float(log_std_init)))

    @classmethod
    def from_spec(cls, spec: VVCSpec, **kwargs) -> "HybridActor":
        return cls(spec.obs_dim, spec.disc_dims, spec.cont_dim, **kwargs)

    def forward(self, obs: torch.Tensor):
        """obs (B, obs_dim) -> (list of logits (B, n_k), mean (B, c), log_std (B, c))."""
        h = self.trunk(obs)
        logits = list(torch.split(self.logits_head(h), self.disc_dims, dim=-1))
        mean = self.mean_head(h)
        if self.state_dependent_std:
            raw = torch.tanh(self.log_std_head(h))
            log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (raw + 1.0)
        else:
            log_std = self.log_std.clamp(self.log_std_min, self.log_std_max).expand_as(mean)
        return logits, mean, log_std

    def dist(self, obs: torch.Tensor) -> HybridDist:
        return HybridDist(*self(obs))


# =============================================================================
# 4. PPO CRITIC: V(s) WITH ONE HEAD PER OBJECTIVE
# =============================================================================
class MultiValueNet(nn.Module):
    """V(s) on a shared trunk, n_out heads (3 = per-term V^(i), 1 = single critic).
    Example: MultiValueNet(20, 3)(obs) -> (B, 3)"""

    def __init__(self, obs_dim: int, n_out: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        self.n_out = int(n_out)
        self.trunk, last = mlp(obs_dim, hidden)
        self.out = init_linear(nn.Linear(last, self.n_out), 1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.out(self.trunk(obs))


# =============================================================================
# 5. SAC CRITIC: ADDITIVE Q OVER DISCRETE DEVICES, ONE HEAD PER OBJECTIVE
# =============================================================================
class HybridQNet(nn.Module):
    """Q^(i)(s, d, c) = sum_k Q^(i)_k(s, c)[d_k]  for every objective i.

    Input obs || cont (the continuous action AFTER tanh, in [-1, 1]).
    Output: list over devices k of tensors (B, n_out, n_k).
    Only the SUM over devices is meaningful; one head alone has no meaning.

    Example (13-bus, n_out 3): output layer 256 -> 111 (= 3 x 37), viewed as
    (B, 3, 37) and split into (B, 3, 33), (B, 3, 2), (B, 3, 2).
    """

    def __init__(self, obs_dim: int, cont_dim: int, disc_dims: Sequence[int],
                 n_out: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        self.disc_dims = [int(n) for n in disc_dims]
        assert len(self.disc_dims) >= 1, "the additive Q needs at least one discrete device"
        self.n_out = int(n_out)
        self.total = sum(self.disc_dims)
        self.trunk, last = mlp(obs_dim + cont_dim, hidden)
        self.out = init_linear(nn.Linear(last, self.n_out * self.total), 1.0)

    @classmethod
    def from_spec(cls, spec: VVCSpec, n_out: int, **kwargs) -> "HybridQNet":
        return cls(spec.obs_dim, spec.cont_dim, spec.disc_dims, n_out, **kwargs)

    def forward(self, obs: torch.Tensor, cont: torch.Tensor) -> List[torch.Tensor]:
        h = self.trunk(torch.cat([obs, cont], dim=-1))
        q = self.out(h).view(-1, self.n_out, self.total)
        return list(torch.split(q, self.disc_dims, dim=-1))

    # Both helpers work on the heads of ONE forward pass, so SAC can compute the
    # taken-action value and the policy expectation without a second forward.
    @staticmethod
    def taken(heads: List[torch.Tensor], disc: torch.Tensor) -> torch.Tensor:
        """Q of the chosen discrete options: sum_k Q_k[d_k], shape (B, n_out).
        disc: (B, n_disc) int64 (the action stored in the replay buffer)."""
        total = 0.0
        for k, h in enumerate(heads):
            idx = disc[:, k].view(-1, 1, 1).expand(-1, h.shape[1], 1)
            total = total + h.gather(-1, idx).squeeze(-1)
        return total

    @staticmethod
    def expected(heads: List[torch.Tensor], probs: List[torch.Tensor]) -> torch.Tensor:
        """Exact E_{d~pi}[Q] = sum_k sum_j pi_k(j) Q_k[j], shape (B, n_out).
        probs: list of (B, n_k), e.g. HybridDist.probs()."""
        return sum((h * p.unsqueeze(1)).sum(dim=-1) for h, p in zip(heads, probs))

    def q_taken(self, obs, cont, disc) -> torch.Tensor:
        return self.taken(self(obs, cont), disc)

    def q_expected(self, obs, cont, probs) -> torch.Tensor:
        return self.expected(self(obs, cont), probs)


class TwinHybridQ(nn.Module):
    """Two independent HybridQNet for clipped double-Q (proposal: twin critic MLPs)."""

    def __init__(self, obs_dim: int, cont_dim: int, disc_dims: Sequence[int],
                 n_out: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        self.q1 = HybridQNet(obs_dim, cont_dim, disc_dims, n_out, hidden)
        self.q2 = HybridQNet(obs_dim, cont_dim, disc_dims, n_out, hidden)
        self.n_out = int(n_out)

    @classmethod
    def from_spec(cls, spec: VVCSpec, n_out: int, **kwargs) -> "TwinHybridQ":
        return cls(spec.obs_dim, spec.cont_dim, spec.disc_dims, n_out, **kwargs)

    def forward(self, obs, cont) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        return self.q1(obs, cont), self.q2(obs, cont)


# =============================================================================
# SELF-TEST:  python -m agents.networks
# =============================================================================
if __name__ == "__main__":
    import itertools

    import numpy as np

    from common.spec import SPEC_13, SPEC_123, check_action

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_params = lambda m: sum(p.numel() for p in m.parameters())

    # 1) shapes on both feeders, both std modes, both critic sizes
    for spec in (SPEC_13, SPEC_123):
        B = 8
        obs = torch.randn(B, spec.obs_dim, device=device)
        for sd in (False, True):
            actor = HybridActor.from_spec(spec, state_dependent_std=sd).to(device)
            dist = actor.dist(obs)
            disc, u = dist.sample()
            assert disc.shape == (B, spec.n_disc) and u.shape == (B, spec.cont_dim)
            assert dist.log_prob(disc, u).shape == (B,)
            assert dist.entropy_disc().shape == (B,) and dist.entropy_cont_gaussian().shape == (B,)
            check_action(spec, to_contract_action(disc[0], torch.tanh(u[0])))
            check_action(spec, to_contract_action(*[x[0] for x in dist.mode()]))
        for n_out in (spec.n_obj, 1):
            v = MultiValueNet(spec.obs_dim, n_out).to(device)
            assert v(obs).shape == (B, n_out)
            q = TwinHybridQ.from_spec(spec, n_out).to(device)
            h1, h2 = q(obs, torch.tanh(u))
            assert [t.shape for t in h1] == [(B, n_out, n) for n in spec.disc_dims]
            assert HybridQNet.taken(h1, disc).shape == (B, n_out)
            assert HybridQNet.expected(h2, dist.probs()).shape == (B, n_out)
        print(f"feeder {spec.feeder}: actor {n_params(actor):,} params, "
              f"twin Q {n_params(q):,} params, Q heads {[tuple(t.shape[1:]) for t in h1]}")

    # 2) tanh correction matches the direct formula (where the direct one is stable)
    u = torch.linspace(-4, 4, 101, dtype=torch.float64)
    assert torch.allclose(tanh_log_det(u), torch.log(1 - torch.tanh(u) ** 2), atol=1e-8)
    print("tanh log-det: OK")

    # 3) the additive expectation is EXACT: enumerate all 132 joint 13-bus options
    spec = SPEC_13
    obs = torch.randn(4, spec.obs_dim, device=device)
    actor = HybridActor.from_spec(spec).to(device)
    qnet = HybridQNet.from_spec(spec, spec.n_obj).to(device)
    dist = actor.dist(obs)
    cont = torch.tanh(dist.sample()[1])
    probs = dist.probs()
    brute = 0.0
    for combo in itertools.product(*[range(n) for n in spec.disc_dims]):
        d = torch.tensor(combo, device=device).expand(4, -1)
        p = torch.stack([probs[k][:, combo[k]] for k in range(spec.n_disc)], -1).prod(-1)
        brute = brute + p.unsqueeze(-1) * qnet.q_taken(obs, cont, d)
    exact = qnet.q_expected(obs, cont, probs)
    assert torch.allclose(brute, exact, atol=1e-4), (brute, exact)
    print(f"exact expectation over 132 joint options: OK (max diff {(brute - exact).abs().max():.1e})")

    # 4) per-head argmax of an additive Q = joint argmax (deterministic consistency)
    heads = qnet(obs[:1], cont[:1])
    w = torch.tensor([1.0, 0.5, 1.0], device=device).view(1, 3, 1)
    best_k = [(h * w).sum(1).argmax(-1).item() for h in heads]
    best_joint = max(itertools.product(*[range(n) for n in spec.disc_dims]),
                     key=lambda c: (HybridQNet.taken(heads, torch.tensor([c], device=device))
                                    * w.view(1, 3)).sum().item())
    assert tuple(best_k) == tuple(best_joint)
    print(f"per-head argmax {best_k} == joint argmax: OK")

    # 5) gradients reach every actor head through the SAC-style actor loss
    a, _, logp_c = dist.rsample_cont()
    loss = (sum((p * lp).sum(-1) for p, lp in zip(probs, dist.log_probs())).mean()
            + logp_c.mean() - qnet.q_expected(obs, a, probs).sum(-1).mean())
    loss.backward()
    for name in ("logits_head", "mean_head", "log_std_head"):
        g = getattr(actor, name).weight.grad
        assert g is not None and g.abs().sum() > 0, f"no gradient in {name}"
    print("gradients reach logits, mean and log_std heads: OK")

    # 6) mode() is deterministic and initial policy is near uniform
    d1, c1 = actor.dist(obs).mode()
    d2, c2 = actor.dist(obs).mode()
    assert torch.equal(d1, d2) and torch.equal(c1, c2)
    ent = actor.dist(obs).entropy_disc().mean().item()
    max_ent = float(np.sum(np.log(spec.disc_dims)))
    print(f"mode deterministic: OK | initial discrete entropy {ent:.3f} / max {max_ent:.3f}")
    print(f"networks.py self-test passed (device {device})")
