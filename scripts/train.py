"""Train DNFT-2.  Example: python scripts/train.py --feature_dir features_syn --out_dir runs/syn --epochs 40"""
import _path, argparse, json
from dnft.config import Config, add_config_args, config_from_args
from dnft.train import fit
ap = argparse.ArgumentParser(); add_config_args(ap); a = ap.parse_args()
m = fit(config_from_args(a))
print(json.dumps({k: m[k] for k in ("test", "rule_quality", "faithfulness", "prune")}, indent=1))
