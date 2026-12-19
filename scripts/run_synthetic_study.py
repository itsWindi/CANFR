"""Implementation-verification ablations on the planted-rule synthetic benchmark (NOT a misinformation benchmark).

python scripts/run_synthetic_study.py --feature_dir features_syn --variants default anchor free2 learned nokd --seeds 0 1
Appends one JSON line per run to --out (default runs/synthetic_study.jsonl).
"""
import _path, argparse, json, os
from dnft.config import Config
from dnft.train import fit
V = {"default": {}, "anchor": {"concept_mode": "anchor"}, "free2": {"n_free": 2}, "learned": {"concept_mode": "learned"},
     "nokd": {"lambda_kd": 0.0}}
ap = argparse.ArgumentParser(); ap.add_argument("--feature_dir", default="features_syn"); ap.add_argument("--variants", nargs="+", default=list(V))
ap.add_argument("--seeds", nargs="+", type=int, default=[0]); ap.add_argument("--epochs", type=int, default=24)
ap.add_argument("--out", default="runs/synthetic_study.jsonl"); a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
for v in a.variants:
    for s in a.seeds:
        cfg = Config(feature_dir=a.feature_dir, out_dir=f"runs/study/{v}_s{s}", epochs=a.epochs, hard_epochs=4, seed=s, **V[v])
        m = fit(cfg, verbose=False)
        row = {"variant": v, "seed": s, **{k: m["test"][k] for k in ("acc", "macro_f1", "auc", "teacher_macro_f1", "ece_calibrated")},
               "rules": m["rule_quality"]["n_rules_alive"], "literals": m["rule_quality"]["mean_literals_per_rule"],
               "active": m["rule_quality"]["active_rules_per_sample"], "mean_rho": m["grounding"]["mean_rho"],
               "suff": m["faithfulness"]["top3_sufficiency"], "comp": m["faithfulness"]["top3_comprehensiveness"],
               "hs": m["faithfulness"]["hard_soft_agreement"], "f1_noimg": m["modality_ablation"]["image"],
               "soft_f1": m["val"]["soft"]["macro_f1"], "hard_f1": m["val"]["hardened"]["macro_f1"], "final_f1": m["val"]["final"]["macro_f1"]}
        open(a.out, "a").write(json.dumps(row) + "\n"); print(row, flush=True)
