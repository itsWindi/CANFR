"""Hardening, pruning and human-readable export of the learned rule base."""
from __future__ import annotations
import json
from typing import List
import torch

from .concepts import CONCEPTS, TERMS
from .data import BatchLoader, FeatureData


def concept_name(j: int) -> str:
    return CONCEPTS[j] if j < len(CONCEPTS) else f"latent{j - len(CONCEPTS) + 1}"


@torch.no_grad()
def mean_usage(model, data: FeatureData, tau: float, device="cpu") -> torch.Tensor:
    model.eval(); tot, n = 0, 0
    for b in BatchLoader(data, 1024, False, device):
        o = model(b, tau, False); tot = tot + o["norm"].sum(0).cpu(); n += o["norm"].shape[0]
    return tot / n


@torch.no_grad()
def prune(model, data: FeatureData, theta: float, tau: float, device="cpu") -> dict:
    """Drop rules with negligible usage and merge duplicate antecedents (keep the heavier rule)."""
    use = mean_usage(model, data, tau, device)
    alive = (use >= theta) & (model.rules.rule_mask.cpu() > 0)
    seen, merged = {}, 0
    w = model.rules.weights().cpu()
    for r in torch.argsort(use, descending=True).tolist():
        if not alive[r]:
            continue
        key = tuple(model.rules.literals(r))
        if key in seen:
            alive[r] = False; merged += 1
        else:
            seen[key] = r
    before = int(model.rules.rule_mask.sum())
    model.rules.rule_mask.copy_(alive.float().to(model.rules.rule_mask.device))
    return {"rules_before": before, "rules_after": int(alive.sum()), "merged_duplicates": merged}


@torch.no_grad()
def export_rulebook(model, class_names: List[str], usage: torch.Tensor | None = None) -> List[dict]:
    rb, rows = model.rules, []
    q = torch.softmax(rb.Y, -1); w = rb.weights()
    for r in range(rb.R):
        if rb.rule_mask[r] <= 0:
            continue
        lits = [(concept_name(j), TERMS[t]) for j, t in rb.literals(r)]
        rows.append({"rule": r, "if": lits, "then": {c: round(float(q[r, k]), 4) for k, c in enumerate(class_names)},
                     "weight": round(float(w[r]), 4), "mean_usage": None if usage is None else round(float(usage[r]), 5)})
    rows.sort(key=lambda x: -(x["mean_usage"] or 0))
    return rows


def rulebook_text(rows: List[dict]) -> str:
    lines = []
    for x in rows:
        cond = " AND ".join(f"{c} is {t}" for c, t in x["if"]) or "(always)"
        cons = ", ".join(f"{k}={v:.2f}" for k, v in x["then"].items())
        u = "" if x["mean_usage"] is None else f"  [usage {x['mean_usage']:.3f}]"
        lines.append(f"R{x['rule']:02d}: IF {cond} THEN {cons}  (w={x['weight']:.2f}){u}")
    return "\n".join(lines)


def save_rulebook(model, class_names, path_prefix: str, usage=None):
    rows = export_rulebook(model, class_names, usage)
    json.dump(rows, open(path_prefix + ".json", "w"), indent=1)
    open(path_prefix + ".txt", "w").write(rulebook_text(rows) + "\n")
    return rows
