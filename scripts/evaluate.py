"""Re-evaluate a trained run on a split and print metrics.  python scripts/evaluate.py --run runs/syn --split test"""
import _path, argparse, json
from dnft.data import FeatureData
from dnft.metrics import collect, faithfulness, grounding, predictive, rule_quality, selective
from dnft.train import load_model, pick_device
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--split", default="test")
ap.add_argument("--feature_dir", default=None); a = ap.parse_args()
dev = pick_device("auto"); model, cfg, ck = load_model(a.run, dev)
data = FeatureData(a.feature_dir or cfg.feature_dir, a.split, cfg.label_set)
c = collect(model, data, cfg, cfg.tau_end, False, None, dev)
res = {"predictive": predictive(c, data.n_classes, ck["temperature"]), "rule_quality": rule_quality(c, model),
       "grounding": grounding(c), "faithfulness": faithfulness(model, data, cfg, cfg.tau_end, dev), "selective": selective(c)}
print(json.dumps(res, indent=1))
