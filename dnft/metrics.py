"""Predictive, calibration, rule-quality, grounding and faithfulness metrics."""
from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from .data import BatchLoader, FeatureData, mask_modality
from .concepts import CONCEPTS, N_ANCHOR


@torch.no_grad()
def collect(model, data: FeatureData, cfg, tau: float, hard: bool = False, mask: Optional[str] = None,
            device="cpu", bs: int = 1024) -> Dict[str, torch.Tensor]:
    model.eval()
    keys = ["p", "logits_nn", "s", "cover", "norm", "default_share"]
    acc = {k: [] for k in keys + ["y", "anchors", "amask"]}
    for b in BatchLoader(data, bs, False, device):
        if mask:
            b = mask_modality(b, mask)
        o = model(b, tau, hard)
        for k in keys:
            acc[k].append(o[k].cpu())
        for k in ("y", "anchors", "amask"):
            acc[k].append(b[k].cpu())
    return {k: torch.cat(v) for k, v in acc.items()}


def accuracy(pred, y): return float((pred == y).float().mean())


def macro_f1(pred: np.ndarray, y: np.ndarray, K: int) -> float:
    f = []
    for k in range(K):
        tp = np.sum((pred == k) & (y == k)); fp = np.sum((pred == k) & (y != k)); fn = np.sum((pred != k) & (y == k))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def auc_binary(score: np.ndarray, y: np.ndarray) -> float:
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def fit_temperature(p: torch.Tensor, y: torch.Tensor) -> float:
    """Temperature scaling of the rule head's log-probabilities (fit on validation)."""
    logp = torch.log(p.clamp_min(1e-8))
    t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=60)
    def closure():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(logp / t.exp(), y); l.backward(); return l
    opt.step(closure)
    return float(t.exp().detach())


def predictive(c: Dict[str, torch.Tensor], K: int, temperature: float = 1.0) -> Dict[str, float]:
    y = c["y"].numpy(); p = c["p"].numpy()
    pt = torch.softmax(torch.log(c["p"].clamp_min(1e-8)) / temperature, -1).numpy()
    pred, pred_nn = p.argmax(1), c["logits_nn"].argmax(1).numpy()
    r = {"acc": accuracy(torch.from_numpy(pred), torch.from_numpy(y)), "macro_f1": macro_f1(pred, y, K),
         "ece": ece(p, y), "ece_calibrated": ece(pt, y),
         "teacher_acc": accuracy(torch.from_numpy(pred_nn), torch.from_numpy(y)), "teacher_macro_f1": macro_f1(pred_nn, y, K),
         "teacher_agreement": float((pred == pred_nn).mean())}
    r["interpretability_tax_f1"] = r["teacher_macro_f1"] - r["macro_f1"]
    if K == 2:
        r["auc"] = auc_binary(p[:, 1], y)
    return r


def rule_quality(c, model, theta: float = 0.1) -> Dict[str, float]:
    norm = c["norm"]
    n_lit = [len(model.rules.literals(r)) for r in range(model.rules.R) if model.rules.rule_mask[r] > 0]
    return {"active_rules_per_sample": float((norm > theta).float().sum(1).mean()),
            "n_rules_alive": int(model.rules.rule_mask.sum()), "mean_literals_per_rule": float(np.mean(n_lit)),
            "coverage_rate": float((c["cover"] >= model.cfg.coverage_threshold).float().mean()),
            "mean_default_share": float(c["default_share"].mean())}


def grounding(c) -> Dict[str, float]:
    out = {}
    for j, n in enumerate(CONCEPTS):
        m = c["amask"][:, j]
        if m.sum() > 2:
            out[f"rho_{n}"] = float(spearmanr(c["s"][m, j].numpy(), c["anchors"][m, j].numpy())[0])
            out[f"dev_{n}"] = float((c["s"][m, j] - c["anchors"][m, j]).abs().mean())
    out["mean_rho"] = float(np.mean([v for k, v in out.items() if k.startswith("rho_")]))
    return out


@torch.no_grad()
def faithfulness(model, data: FeatureData, cfg, tau: float, device="cpu", k: int = 3, n: int = 2000) -> Dict[str, float]:
    """Rule-only tests. Because p is computed from rules only, restricting to rules is exact by construction;
    these quantify *how concentrated* the decision is in the explained rules."""
    model.eval(); d = data.subset(n)
    suff, comp, hs = [], [], []
    for b in BatchLoader(d, 512, False, device):
        o = model(b, tau, False)
        pred = o["p"].argmax(1)
        contrib = o["norm"] * torch.softmax(model.rules.Y, -1)[:, :][None].expand(o["norm"].shape[0], -1, -1).gather(
            2, pred[:, None, None].expand(-1, o["norm"].shape[1], 1)).squeeze(-1)
        top = contrib.topk(min(k, contrib.shape[1]), dim=1).indices
        keep = torch.zeros_like(o["norm"], dtype=torch.bool).scatter_(1, top, True)
        o_keep = model(b, tau, False, drop_rules=~keep)
        o_drop = model(b, tau, False, drop_rules=keep)
        suff.append((o_keep["p"].argmax(1) == pred).float())
        pc = o["p"].gather(1, pred[:, None]).squeeze(1); pd = o_drop["p"].gather(1, pred[:, None]).squeeze(1)
        comp.append(pc - pd)
        o_h = model(b, tau, True)
        hs.append((o_h["p"].argmax(1) == pred).float())
    return {f"top{k}_sufficiency": float(torch.cat(suff).mean()), f"top{k}_comprehensiveness": float(torch.cat(comp).mean()),
            "hard_soft_agreement": float(torch.cat(hs).mean())}


def selective(c) -> Dict[str, float]:
    """Risk at 100/90/80% coverage when abstaining on lowest rule mass."""
    order = torch.argsort(c["cover"], descending=True)
    correct = (c["p"].argmax(1) == c["y"]).float()[order]
    out = {}
    for frac in (1.0, 0.9, 0.8):
        m = int(len(correct) * frac); out[f"acc_at_cov{int(frac*100)}"] = float(correct[:m].mean())
    return out
