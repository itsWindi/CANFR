"""Training objective: L = w*CE(rules) + lt*CE(teacher) + lkd*KD + lc*L_con + ll*L_len + ld*L_div + le*L_ent + lu*L_use."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from .concepts import N_ANCHOR


def schedule(epoch_f: float, cfg) -> dict:
    """Schedules over fractional epoch (see Fig. 4 of the paper)."""
    e_an = max(cfg.anneal_frac * cfg.epochs, 1e-6)
    ramp = min(1.0, epoch_f / e_an)
    tau = max(cfg.tau_end, cfg.tau_start * (cfg.tau_end / cfg.tau_start) ** (epoch_f / e_an))
    return {"tau": tau,
            "w_rule": min(1.0, epoch_f / max(cfg.warmup_epochs, 1e-6)),
            "lam_ent": cfg.lambda_ent_max * ramp,
            "lam_con": cfg.lambda_con * (1.0 - 0.5 * ramp),
            "hard": epoch_f >= cfg.epochs - cfg.hard_epochs}


def compute_losses(out, b, model, cfg, sch, class_w=None):
    y = b["y"]
    logp = torch.log(out["p"].clamp_min(1e-8))
    nll = F.nll_loss(logp, y, weight=class_w)
    ce_nn = F.cross_entropy(out["logits_nn"], y, weight=class_w)
    qt = torch.softmax(out["logits_nn"].detach(), -1)
    kd = (qt * (torch.log(qt.clamp_min(1e-8)) - logp)).sum(-1).mean()
    m = b["amask"].float()
    con = (((out["s"][:, :N_ANCHOR] - b["anchors"]) ** 2) * m).sum() / m.sum().clamp_min(1.0)
    pi = out["pi"]                                   # [R, J, T+1]
    R, J, T1 = pi.shape
    n_lit = (1.0 - pi[..., -1]).sum(-1)               # expected literals per rule
    l_len = F.relu(n_lit - cfg.max_literals).mean() + 0.02 * n_lit.mean() / J
    flat = F.normalize(pi.reshape(R, -1), dim=-1)
    sim = flat @ flat.t()
    l_div = (sim.sum() - sim.diag().sum()) / max(R * (R - 1), 1)
    l_ent = -(pi * torch.log(pi.clamp_min(1e-8))).sum(-1).mean()
    use = out["norm"].mean(0) * model.rules.rule_mask
    u = use / use.sum().clamp_min(1e-8)
    l_use = (u * torch.log(u.clamp_min(1e-8))).sum() + math.log(max(int(model.rules.rule_mask.sum().item()), 1))
    w = sch["w_rule"]
    total = (w * nll + cfg.lambda_teacher * ce_nn + w * cfg.lambda_kd * kd + sch["lam_con"] * con
             + w * (cfg.lambda_len * l_len + cfg.lambda_div * l_div + sch["lam_ent"] * l_ent + cfg.lambda_use * l_use))
    parts = {"nll": nll, "ce_nn": ce_nn, "kd": kd, "con": con, "len": l_len, "div": l_div, "ent": l_ent, "use": l_use}
    return total, {k: float(v.detach()) for k, v in parts.items()}
