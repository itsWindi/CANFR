"""DNFT-2 model: fusion transformer -> anchored concepts -> ordered fuzzification -> differentiable rule base.

Faithfulness by construction: the prediction p is a function of the concept vector s ONLY, through the
rule base. There is no path from the fused representation z to p. A separate teacher head reads z and is
used for knowledge distillation and for measuring the interpretability tax; it is never used for the label.
"""
from __future__ import annotations
import math
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .concepts import N_ANCHOR


def _inv_softplus(x: float) -> float:
    return math.log(math.expm1(x))


class FusionTransformer(nn.Module):
    """Tokens: [CLS, text, image, meta, sim]; modality-type embeddings; key-padding mask for missing image."""

    def __init__(self, cfg: Config, meta_dim: int):
        super().__init__()
        d = cfg.d_model
        self.pt, self.pi = nn.Linear(cfg.clip_dim, d), nn.Linear(cfg.clip_dim, d)
        self.pm = nn.Sequential(nn.Linear(meta_dim, 64), nn.GELU(), nn.Linear(64, d))
        self.ps = nn.Linear(1, d)
        self.ln_in = nn.LayerNorm(d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.type_emb = nn.Embedding(5, d)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 2 * d, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, text, img, has_img, meta):
        B = text.shape[0]
        sim = (F.normalize(text, dim=-1) * F.normalize(img, dim=-1)).sum(-1) * has_img.float()
        toks = torch.stack([self.cls.expand(B, -1, -1)[:, 0], self.pt(text), self.pi(img), self.pm(meta),
                            self.ps(sim[:, None])], dim=1)
        toks = self.ln_in(toks) + self.type_emb.weight[None]
        pad = torch.zeros(B, 5, dtype=torch.bool, device=text.device)
        pad[:, 2] = ~has_img
        pad[:, 4] = ~has_img
        out = self.enc(toks, src_key_padding_mask=pad)
        return self.norm(out[:, 0]), sim


class ConceptLayer(nn.Module):
    """s_j = clip(a_j + delta*tanh(Delta_j(z))) for anchored concepts (mixed mode); sigmoid for free ones."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.n_free, self.mode, self.delta = cfg.n_free, cfg.concept_mode, cfg.delta
        self.head = nn.Linear(cfg.d_model, N_ANCHOR + cfg.n_free)

    @property
    def n_concepts(self) -> int:
        return N_ANCHOR + self.n_free

    def forward(self, z, anchors, amask):
        o = self.head(z)
        a = torch.where(amask, anchors, torch.full_like(anchors, 0.5))
        if self.mode == "anchor":
            s_a = a
        elif self.mode == "learned":
            s_a = torch.sigmoid(o[:, :N_ANCHOR])
        else:
            s_a = (a + self.delta * torch.tanh(o[:, :N_ANCHOR])).clamp(0, 1)
        s = torch.cat([s_a, torch.sigmoid(o[:, N_ANCHOR:])], 1)
        present = torch.cat([amask, torch.ones(z.shape[0], self.n_free, dtype=torch.bool, device=z.device)], 1)
        return s, present


class OrderedFuzzifier(nn.Module):
    """Gaussian MFs whose centres are cumsum(softmax(g)) so that c_LOW < c_MED < c_HIGH always holds."""

    def __init__(self, n_vars: int, cfg: Config):
        super().__init__()
        T = cfg.n_terms
        self.T, self.sigma_min, self.missing = T, cfg.sigma_min, cfg.missing_membership
        c0 = torch.linspace(0.15, 0.85, T)
        edges = torch.cat([c0[:1], c0[1:] - c0[:-1], 1 - c0[-1:]])  # T+1 positive gaps summing to 1
        self.g = nn.Parameter(edges.log().repeat(n_vars, 1))
        self.sig_raw = nn.Parameter(torch.full((n_vars, T), _inv_softplus(0.18 - cfg.sigma_min)))

    def centers(self) -> torch.Tensor:
        return torch.softmax(self.g, -1).cumsum(-1)[:, : self.T]

    def sigmas(self) -> torch.Tensor:
        return self.sigma_min + F.softplus(self.sig_raw)

    def forward(self, s, present):
        c, sg = self.centers(), self.sigmas()
        mu = torch.exp(-((s[..., None] - c[None]) ** 2) / (2 * sg[None] ** 2))
        return torch.where(present[..., None], mu, torch.full_like(mu, self.missing))


class RuleBase(nn.Module):
    """R fuzzy rules. Antecedent term per concept is a soft choice over {LOW, MED, HIGH, ANY}."""

    def __init__(self, n_vars: int, n_classes: int, cfg: Config):
        super().__init__()
        R, T, J, K = cfg.n_rules, cfg.n_terms, n_vars, n_classes
        self.R, self.T, self.J, self.K, self.eps = R, T, J, K, cfg.literal_eps
        A = 0.5 * torch.randn(R, J, T + 1)
        A[..., T] += 1.0  # start with short rules (mostly ANY)
        self.A = nn.Parameter(A)
        self.log_w = nn.Parameter(torch.full((R,), _inv_softplus(1.0 - 1e-3)))
        self.Y = nn.Parameter(0.5 * torch.randn(R, K))
        self.y0 = nn.Parameter(torch.zeros(K))
        self.log_delta = nn.Parameter(torch.tensor(math.log(cfg.default_delta)))
        self.register_buffer("rule_mask", torch.ones(R))
        self.register_buffer("hard_idx", torch.zeros(R, J, dtype=torch.long))
        self.is_hard = False

    def weights(self):
        return (F.softplus(self.log_w) + 1e-3) * self.rule_mask

    def antecedent(self, tau: float, hard: bool = False) -> torch.Tensor:
        if self.is_hard:
            return F.one_hot(self.hard_idx, self.T + 1).float()
        pi = torch.softmax(self.A / tau, -1)
        if hard:  # straight-through one-hot
            oh = F.one_hot(pi.argmax(-1), self.T + 1).float()
            return oh + pi - pi.detach()
        return pi

    def forward(self, mu: torch.Tensor, tau: float = 0.2, hard: bool = False,
                drop_rules: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B = mu.shape[0]
        pi = self.antecedent(tau, hard)
        mu_ext = torch.cat([mu, torch.ones(B, self.J, 1, device=mu.device, dtype=mu.dtype)], -1)
        lit = torch.einsum("bjt,rjt->brj", mu_ext, pi)
        phi = torch.exp(torch.log(lit + self.eps).sum(-1))            # product t-norm in log space
        act = self.weights()[None] * phi
        if drop_rules is not None:                                      # for faithfulness tests
            act = act * (~drop_rules).float()
        cover = act.sum(-1)
        delta = self.log_delta.exp()
        denom = cover + delta
        norm = act / denom[:, None]
        q, q0 = torch.softmax(self.Y, -1), torch.softmax(self.y0, -1)
        p = norm @ q + (delta / denom)[:, None] * q0
        return {"p": p, "phi": phi, "act": act, "norm": norm, "cover": cover, "lit": lit, "pi": pi,
                "default_share": delta / denom}

    # ---- rule-book helpers ----
    def harden(self):
        self.hard_idx.copy_(self.A.argmax(-1)); self.is_hard = True

    def literals(self, r: int):
        idx = self.hard_idx[r] if self.is_hard else self.A[r].argmax(-1)
        return [(j, int(t)) for j, t in enumerate(idx.tolist()) if t < self.T]


class DNFT2(nn.Module):
    def __init__(self, cfg: Config, meta_dim: int, n_classes: int):
        super().__init__()
        self.cfg, self.n_classes = cfg, n_classes
        self.fusion = FusionTransformer(cfg, meta_dim)
        self.concepts = ConceptLayer(cfg)
        J = self.concepts.n_concepts
        self.fuzz = OrderedFuzzifier(J, cfg)
        self.rules = RuleBase(J, n_classes, cfg)
        self.teacher = nn.Sequential(nn.Linear(cfg.d_model, cfg.teacher_hidden), nn.GELU(),
                                     nn.Linear(cfg.teacher_hidden, n_classes))

    def rule_params(self):
        return list(self.fuzz.parameters()) + list(self.rules.parameters())

    def other_params(self):
        r = {id(p) for p in self.rule_params()}
        return [p for p in self.parameters() if id(p) not in r]

    def from_concepts(self, s, present, tau: float = 0.2, hard: bool = False, drop_rules=None):
        """Prediction from concept values only (used by counterfactual search and faithfulness tests)."""
        with torch.autocast(device_type=s.device.type, enabled=False):
            mu = self.fuzz(s.float(), present)
            return self.rules(mu, tau, hard, drop_rules)

    def forward(self, b: Dict[str, torch.Tensor], tau: float = 0.2, hard: bool = False, drop_rules=None):
        z, sim = self.fusion(b["text"], b["img"], b["has_img"], b["meta"])
        z = z.float()
        s, present = self.concepts(z, b["anchors"], b["amask"])
        out = self.from_concepts(s, present, tau, hard, drop_rules)
        out.update({"s": s, "present": present, "z": z, "sim": sim, "logits_nn": self.teacher(z)})
        return out
