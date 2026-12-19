"""Native explanations: top rules, memberships, template text and exact concept-space counterfactuals."""
from __future__ import annotations
import itertools
from typing import Dict, List
import torch

from .concepts import CONCEPTS, DISPLAY, TERMS
from .rulebook import concept_name


def _disp(j: int) -> str:
    return DISPLAY.get(CONCEPTS[j], CONCEPTS[j]) if j < len(CONCEPTS) else f"latent concept {j - len(CONCEPTS) + 1}"


@torch.no_grad()
def counterfactual(model, s: torch.Tensor, present: torch.Tensor, pred: int, tau: float, grid: int = 21,
                   max_edit: int = 2, topn: int = 3) -> List[dict]:
    """Smallest L1 edit of at most `max_edit` concepts (on a grid) that changes the predicted class."""
    J = s.numel(); g = torch.linspace(0, 1, grid, device=s.device)
    for k in range(1, max_edit + 1):
        cands, meta = [], []
        for js in itertools.combinations([j for j in range(J) if present[j]], k):
            for vals in itertools.product(range(grid), repeat=k):
                t = s.clone()
                for j, v in zip(js, vals):
                    t[j] = g[v]
                cands.append(t); meta.append((js, vals))
        if not cands:
            break
        S = torch.stack(cands)
        o = model.from_concepts(S, present[None].expand(len(S), -1), tau, False)
        flips = o["p"].argmax(1) != pred
        if flips.any():
            cost = (S - s[None]).abs().sum(1); cost[~flips] = 1e9
            res = []
            for i in cost.argsort()[:topn].tolist():
                if cost[i] > 1e8:
                    break
                js, _ = meta[i]
                res.append({"edits": {concept_name(j): (round(float(s[j]), 2), round(float(S[i, j]), 2)) for j in js},
                            "new_class": int(o["p"][i].argmax()), "p_new": round(float(o["p"][i].max()), 3),
                            "cost": round(float(cost[i]), 3)})
            return res
    return []


@torch.no_grad()
def explain_batch(model, b: Dict[str, torch.Tensor], class_names: List[str], tau: float, topk: int = 3,
                  cf: bool = True, abstain_below: float | None = None) -> List[dict]:
    model.eval()
    o = model(b, tau, False)
    q = torch.softmax(model.rules.Y, -1)
    res = []
    for i in range(o["p"].shape[0]):
        pred = int(o["p"][i].argmax()); s, present = o["s"][i], o["present"][i]
        mu = o["p"].new_tensor(0)
        mu = model.fuzz(s[None], present[None])[0]
        concepts = []
        for j in range(s.numel()):
            t = int(mu[j].argmax()) if present[j] else None
            concepts.append({"concept": concept_name(j), "value": round(float(s[j]), 3),
                             "term": None if t is None else TERMS[t], "mu": None if t is None else round(float(mu[j, t]), 3)})
        contrib = o["norm"][i] * q[:, pred]
        top = contrib.topk(topk).indices.tolist()
        rules = []
        for r in top:
            if contrib[r] <= 1e-4:
                continue
            lits = [(concept_name(j), TERMS[t]) for j, t in model.rules.literals(r)]
            rules.append({"rule": r, "if": lits, "then": class_names[int(q[r].argmax())],
                          "q_pred": round(float(q[r, pred]), 3), "share_of_rule_mass": round(float(o["norm"][i, r]), 3),
                          "contribution": round(float(contrib[r]), 3)})
        abst = abstain_below is not None and float(o["cover"][i]) < abstain_below
        text = f"Classified as {class_names[pred]} (p={float(o['p'][i, pred]):.2f})."
        if abst:
            text = f"Low rule coverage ({float(o['cover'][i]):.3f}): no learned rule applies; abstaining. " + text
        parts = []
        for r in rules:
            cond = " and ".join(f"{_disp([n for n in range(len(CONCEPTS) + 10) if concept_name(n) == c][0])} is {t}"
                                for c, t in r["if"])
            cond = cond or "no condition is required (baseline rule)"
            parts.append(f"{cond} ({100 * r['share_of_rule_mass']:.0f}% of rule mass)")
        if parts:
            text += " Main reasons: " + "; ".join(parts) + "."
        cfs = counterfactual(model, s, present, pred, tau) if cf else []
        res.append({"pred": class_names[pred], "p": [round(float(x), 4) for x in o["p"][i]], "coverage": round(float(o["cover"][i]), 4),
                    "abstain": abst, "concepts": concepts, "rules": rules, "text": text, "counterfactuals": cfs})
    return res
