"""Create a planted-rule synthetic benchmark in the cached-feature format (smoke tests / demos)."""
import _path, argparse
from dnft.data import make_synthetic
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="features_syn"); ap.add_argument("--n_train", type=int, default=6000)
ap.add_argument("--n_val", type=int, default=1500); ap.add_argument("--n_test", type=int, default=1500)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
print(make_synthetic(a.out, (a.n_train, a.n_val, a.n_test), a.seed)); print("written to", a.out)
