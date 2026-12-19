"""Print native explanations.  python scripts/explain.py --run runs/syn --split test --n 3"""
import _path, argparse, json, torch
from dnft.data import FeatureData
from dnft.explain import explain_batch
from dnft.train import load_model, pick_device
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--split", default="test")
ap.add_argument("--feature_dir", default=None); ap.add_argument("--n", type=int, default=3); ap.add_argument("--start", type=int, default=0)
ap.add_argument("--json", action="store_true"); a = ap.parse_args()
dev = pick_device("auto"); model, cfg, ck = load_model(a.run, dev)
data = FeatureData(a.feature_dir or cfg.feature_dir, a.split, cfg.label_set)
idx = torch.arange(a.start, a.start + a.n)
ex = explain_batch(model, data.batch(idx, dev), data.class_names, cfg.tau_end, abstain_below=cfg.coverage_threshold)
for i, e in zip(idx.tolist(), ex):
    if a.json:
        print(json.dumps(e, indent=1)); continue
    print(f"--- sample {i}: {data.titles[i][:100]!r}  true={data.class_names[int(data.y[i])]}")
    print(e["text"])
    for r in e["rules"]:
        print("   IF " + (" AND ".join(f"{c} is {t}" for c, t in r["if"]) or "(always)") + f" THEN {r['then']}  (share {r['share_of_rule_mass']:.2f})")
    if e["counterfactuals"]:
        c = e["counterfactuals"][0]; print("   counterfactual:", c["edits"], "->", data.class_names[c["new_class"]], f"(p={c['p_new']})")
    else:
        print("   counterfactual: none within 2 concept edits")
