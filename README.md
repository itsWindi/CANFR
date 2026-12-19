# DNFT-2 — concept-grounded differentiable neuro-fuzzy rule network for multimodal fake-news detection

Reference implementation of the architecture described in the accompanying IEEE paper (`paper/dnft2.pdf`).
It replaces the original DNFT design (scalar projections -> Gaussian MFs -> rules -> **MLP that also saw the fused features**)
with a design whose explanations are faithful by construction:

```
title / image / metadata
   -> CLIP text+image embeddings (cached), metadata MLP, cosine "sim token"
   -> 2-layer fusion transformer over [CLS, text, image, meta, sim]  (modality dropout + missing-image mask)
   -> concept bottleneck: s_j = clip(a_j + delta*tanh(D_j(z)))   a_j = transparent anchor (lexicon / CLIP cosine / statistics)
   -> ordered Gaussian fuzzification (centres = cumsum(softmax(g)) so LOW < MED < HIGH always)
   -> differentiable rule base: soft choice of {LOW, MED, HIGH, ANY} per concept, product t-norm in log space,
      normalised firing + default rule  ->  class distribution p
   p depends on the concept vector ONLY (no z -> p path).  A teacher MLP on z exists only for KD / measuring the interpretability tax.
```

## Quick start (synthetic benchmark, CPU, ~2 min)
```bash
pip install -r requirements.txt
make test            # 11 unit/integration tests
make demo            # synthetic data -> train -> explanations -> rule book
```
The synthetic benchmark has planted IF-THEN rules; it verifies the *implementation*, it is **not** a misinformation benchmark.

## Real data: Fakeddit
```bash
# 1) records + images  (dead links are kept as missing-image samples)
python scripts/prepare_fakeddit.py --tsv_dir /path/to/fakeddit --out_dir data --max_train 100000 --workers 32
# 2) CLIP features + anchors + train-only scalers  (needs `transformers`, GPU recommended)
python scripts/extract_features.py --data_dir data --out_dir features
# 3) train / evaluate / explain
python scripts/train.py    --feature_dir features --out_dir runs/fakeddit2 --label_set 2way
python scripts/evaluate.py --run runs/fakeddit2 --split test
python scripts/explain.py  --run runs/fakeddit2 --split test --n 5
```
Outputs in `runs/<name>/`: `model.pt`, `config.json`, `log.csv`, `metrics.json`, `rulebook.txt|json`.

**Please verify before trusting results**
* Label convention: the code assumes `6_way_label == 0` means *True* (non-fake) and derives 2-way as `6_way != 0`. Check a few rows.
* `subreddit` / `author` are dropped on purpose (they can leak the label). `score`, `num_comments`, `upvote_ratio` are post-publication
  signals; if you want a pure content model, run with metadata masked (`mask_modality(..., "meta")`) and report both.
* `scripts/extract_features.py` (CLIP, Hugging Face) and `scripts/prepare_fakeddit.py` (network) were **not executed** in the authoring
  sandbox (no model-hub / dataset access). Everything downstream of the cached features was executed and tested.

## Layout
`dnft/concepts.py` anchors & scalers · `dnft/data.py` features, loaders, synthetic generator · `dnft/model.py` architecture ·
`dnft/losses.py` objective & schedules · `dnft/train.py` pipeline (soft -> hard -> prune -> fine-tune -> calibrate) ·
`dnft/metrics.py` · `dnft/explain.py` · `dnft/rulebook.py` · `tests/` · `scripts/`.

## Useful switches
`--concept_mode {mixed,anchor,learned}` · `--delta` · `--n_free N` (optional un-anchored concepts; hurt generalisation on the synthetic study) ·
`--n_rules` · `--label_set {2way,3way,6way}` · `--class_weight balanced` · `--lambda_kd 0` (disable distillation) · `--amp true`.
