PY ?= python3
test:
	$(PY) -m pytest -q tests
synthetic:
	$(PY) scripts/make_synthetic.py --out features_syn
demo: synthetic
	$(PY) scripts/train.py --feature_dir features_syn --out_dir runs/syn --epochs 24 --hard_epochs 4
	$(PY) scripts/explain.py --run runs/syn --split test --n 3
	@echo "--- learned rule book ---"; head -20 runs/syn/rulebook.txt
