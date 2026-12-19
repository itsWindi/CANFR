"""Training pipeline: soft joint training -> hard straight-through phase -> harden -> prune -> fine-tune -> calibrate -> test."""
from __future__ import annotations
import copy, csv, json, math, os, time
import numpy as np
import torch

from .config import Config
from .data import (BatchLoader, FeatureData, META_DIM, N_CLASSES, apply_modality_dropout)
from .losses import compute_losses, schedule
from .metrics import collect, faithfulness, fit_temperature, grounding, predictive, rule_quality, selective
from .model import DNFT2
from .rulebook import mean_usage, prune, save_rulebook


def pick_device(name: str) -> torch.device:
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else ("cpu" if name == "auto" else name))


def set_seed(s: int):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def _class_weights(data: FeatureData, cfg: Config, device):
    if cfg.class_weight != "balanced":
        return None
    cnt = torch.bincount(data.y, minlength=data.n_classes).float().clamp_min(1)
    return (cnt.sum() / (len(cnt) * cnt)).to(device)


def _train_steps(model, loader, opt, cfg, device, epoch0: float, n_epochs: float, sch_override=None, cw=None, log=None):
    model.train()
    steps = len(loader); logs = []
    for i, b in enumerate(loader):
        ef = epoch0 + i / steps
        sch = sch_override or schedule(ef, cfg)
        b = apply_modality_dropout(b, cfg.modality_dropout)
        lr_mult = max(0.05, 0.5 * (1 + math.cos(math.pi * min(ef / cfg.epochs, 1.0)))) * min(1.0, (ef + 0.05) / 0.5)
        for g, base in zip(opt.param_groups, (cfg.lr, cfg.lr_rules)):
            g["lr"] = base * lr_mult
        out = model(b, sch["tau"], sch["hard"])
        loss, parts = compute_losses(out, b, model, cfg, sch, cw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        logs.append({"loss": float(loss.detach()), **parts})
    return {k: float(np.mean([l[k] for l in logs])) for k in logs[0]}


def evaluate_val(model, data, cfg, device, hard):
    c = collect(model, data, cfg, cfg.tau_end, hard, None, device)
    return predictive(c, data.n_classes), c


def fit(cfg: Config, verbose: bool = True) -> dict:
    set_seed(cfg.seed); device = pick_device(cfg.device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    open(os.path.join(cfg.out_dir, "config.json"), "w").write(cfg.to_json())
    tr, va, te = (FeatureData(cfg.feature_dir, s, cfg.label_set) for s in ("train", "val", "test"))
    K = N_CLASSES[cfg.label_set]
    model = DNFT2(cfg, META_DIM, K).to(device)
    opt = torch.optim.AdamW([{"params": model.other_params(), "lr": cfg.lr}, {"params": model.rule_params(), "lr": cfg.lr_rules}],
                            weight_decay=cfg.weight_decay)
    loader = BatchLoader(tr, cfg.batch_size, True, device, cfg.seed)
    cw = _class_weights(tr, cfg, device)
    e_an = cfg.anneal_frac * cfg.epochs
    best, best_state, rows = -1.0, None, []
    t0 = time.time()
    for ep in range(cfg.epochs):
        tr_log = _train_steps(model, loader, opt, cfg, device, float(ep), 1.0, cw=cw)
        sch = schedule(ep + 1.0 - 1e-6, cfg)
        vm, _ = evaluate_val(model, va, cfg, device, sch["hard"])
        row = {"epoch": ep + 1, "tau": round(sch["tau"], 3), "hard": int(sch["hard"]), **{k: round(v, 4) for k, v in tr_log.items()},
               **{f"val_{k}": round(v, 4) for k, v in vm.items()}}
        rows.append(row)
        if ep + 1 >= e_an and vm["macro_f1"] > best:  # only select among (near-)crisp epochs
            best, best_state = vm["macro_f1"], copy.deepcopy(model.state_dict())
        if verbose:
            print(f"ep {ep+1:3d} tau={sch['tau']:.2f} loss={tr_log['loss']:.3f} nll={tr_log['nll']:.3f} con={tr_log['con']:.4f} "
                  f"val_acc={vm['acc']:.3f} f1={vm['macro_f1']:.3f} teacher_f1={vm['teacher_macro_f1']:.3f} [{time.time()-t0:.0f}s]", flush=True)
    with open(os.path.join(cfg.out_dir, "log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- harden, prune, fine-tune ----
    soft_vm, _ = evaluate_val(model, va, cfg, device, False)
    model.rules.harden()
    hard_vm, _ = evaluate_val(model, va, cfg, device, False)
    prune_info = prune(model, tr, cfg.prune_theta, cfg.tau_end, device)
    pruned_vm, _ = evaluate_val(model, va, cfg, device, False)
    snapshot = copy.deepcopy(model.state_dict())
    final_vm = pruned_vm
    if cfg.post_epochs > 0:
        ft_sch = {"tau": cfg.tau_end, "w_rule": 1.0, "lam_ent": 0.0, "lam_con": cfg.lambda_con * 0.5, "hard": True}
        for e in range(cfg.post_epochs):
            _train_steps(model, loader, opt, Config(**{**cfg.__dict__, "epochs": 10**6}), device, 0.0, 1.0, sch_override=ft_sch, cw=cw)
        ft_vm, _ = evaluate_val(model, va, cfg, device, False)
        if ft_vm["macro_f1"] >= pruned_vm["macro_f1"] - 0.002:
            final_vm = ft_vm
        else:
            model.load_state_dict(snapshot)
    # ---- calibration + test ----
    cv = collect(model, va, cfg, cfg.tau_end, False, None, device)
    T = fit_temperature(cv["p"], cv["y"])
    c = collect(model, te, cfg, cfg.tau_end, False, None, device)
    usage = mean_usage(model, tr, cfg.tau_end, device)
    rows_rb = save_rulebook(model, te.class_names, os.path.join(cfg.out_dir, "rulebook"), usage)
    metrics = {"test": predictive(c, K, T), "temperature": T, "rule_quality": rule_quality(c, model), "grounding": grounding(c),
               "faithfulness": faithfulness(model, te, cfg, cfg.tau_end, device), "selective": selective(c),
               "modality_ablation": {m: predictive(collect(model, te, cfg, cfg.tau_end, False, m, device), K)["macro_f1"] for m in ("image", "meta")},
               "val": {"soft": soft_vm, "hardened": hard_vm, "pruned": pruned_vm, "final": final_vm},
               "prune": prune_info, "n_params": sum(p.numel() for p in model.parameters()), "train_seconds": round(time.time() - t0, 1)}
    json.dump(metrics, open(os.path.join(cfg.out_dir, "metrics.json"), "w"), indent=2)
    torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__, "temperature": T, "n_classes": K,
                "is_hard": model.rules.is_hard}, os.path.join(cfg.out_dir, "model.pt"))
    return metrics


def load_model(run_dir: str, device="cpu"):
    ck = torch.load(os.path.join(run_dir, "model.pt"), map_location=device, weights_only=False)
    cfg = Config.from_dict(ck["config"])
    m = DNFT2(cfg, META_DIM, ck["n_classes"])
    m.load_state_dict(ck["state_dict"]); m.rules.is_hard = ck["is_hard"]
    return m.to(device).eval(), cfg, ck
