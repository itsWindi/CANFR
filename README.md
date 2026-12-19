

# CANFR — Concept-Anchored Neuro-Fuzzy Rule Network for Multimodal Fake-News Detection

Reference implementation of the architecture described in the accompanying paper, **CANFR: A Concept-Anchored Neuro-Fuzzy Rule Network for Faithful Multimodal Fake-News Detection** (`canfr.pdf`).

CANFR replaces the original DNFT design (scalar projections → Gaussian MFs → rules → **MLP that also saw the fused features**) with a design whose explanations are faithful by construction:

```text
title / image / metadata
   -> CLIP text+image embeddings (cached), metadata MLP, cosine "sim token"
   -> 2-layer fusion transformer over [CLS, text, image, meta, sim]
      (modality dropout + missing-image mask)
   -> concept bottleneck: s_j = clip(a_j + delta*tanh(D_j(z)))
      a_j = transparent anchor (lexicon / CLIP cosine / statistics)
   -> ordered Gaussian fuzzification
      (centres = cumsum(softmax(g)) so LOW < MED < HIGH always)
   -> differentiable rule base: soft choice of {LOW, MED, HIGH, ANY}
      per concept, product t-norm in log space,
      normalised firing + default rule -> class distribution p

   p depends on the concept vector ONLY (no z -> p path).
   A teacher MLP on z exists only for KD / measuring the interpretability tax.
```

## Quick Start (Synthetic Benchmark, CPU, ~2 min)

```bash
pip install -r requirements.txt

make test            # 11 unit/integration tests
make demo            # synthetic data -> train -> explanations -> rule book
```

The synthetic benchmark has planted IF-THEN rules; it verifies the **implementation**, not misinformation-detection performance on a real-world dataset.

## Real Data: Fakeddit

```bash
# 1) Records + images (dead links are kept as missing-image samples)
python scripts/prepare_fakeddit.py --tsv_dir /path/to/fakeddit --out_dir data --max_train 100000 --workers 32

# 2) CLIP features + anchors + train-only scalers
#    Requires transformers; GPU recommended
python scripts/extract_features.py --data_dir data --out_dir features

# 3) Train / evaluate / explain
python scripts/train.py    --feature_dir features --out_dir runs/canfr_fakeddit --label_set 2way
python scripts/evaluate.py --run runs/canfr_fakeddit --split test
python scripts/explain.py  --run runs/canfr_fakeddit --split test --n 5
```

Outputs in `runs/<name>/`:

- `model.pt`
- `config.json`
- `log.csv`
- `metrics.json`
- `rulebook.txt` / `rulebook.json`

## Please Verify Before Trusting Results

- **Label convention:** The code assumes `6_way_label == 0` means *True* (non-fake) and derives the 2-way label as `6_way != 0`. Check a few rows against the dataset documentation and sample records before training.

- **Potential metadata leakage:** `subreddit` and `author` are dropped on purpose because they can leak the label. `score`, `num_comments`, and `upvote_ratio` are post-publication signals. If you want a pure content model, run with metadata masked (`mask_modality(..., "meta")`) and report both settings.

- **Dataset and feature preparation:** `scripts/prepare_fakeddit.py` requires dataset/network access. `scripts/extract_features.py` uses CLIP through Hugging Face and requires model access. These preparation steps were not executed in the original authoring sandbox (no model-hub / dataset access). Everything downstream of the cached features was executed and tested.

- **Evaluation status:** Evaluation on Fakeddit has not yet been performed. The synthetic benchmark validates the implementation, not real-world fake-news detection performance. Do not present synthetic results as Fakeddit results.

## Repository Layout

```text
.
├── canfr.tex              # LaTeX paper source
├── canfr.pdf              # Compiled paper
├── refs.bib               # Bibliography
├── figs/
│   ├── common.tex
│   ├── fig_arch.png       # Architecture diagram
│   ├── fig_data.png       # Data pipeline diagram
│   ├── fig_eval.png       # Evaluation diagram
│   ├── fig_example.png    # Example explanation
│   ├── fig_fuzz.png       # Fuzzification diagram
│   ├── fig_rules.png      # Rule-base diagram
│   ├── fig_sched.png      # Training schedule diagram
│   └── *.tex              # Editable diagram sources
├── dnft/
│   ├── concepts.py
│   ├── data.py
│   ├── model.py
│   ├── losses.py
│   ├── train.py
│   ├── metrics.py
│   ├── explain.py
│   └── rulebook.py
├── tests/
└── scripts/
```

The `dnft/` Python package name is retained for implementation compatibility. It does not mean that CANFR is a second version of DNFT.

## Useful Switches

| Argument | Description |
|---|---|
| `--concept_mode {mixed,anchor,learned}` | Selects the concept representation mode |
| `--delta` | Controls concept residual adjustment |
| `--n_free N` | Optional number of unanchored concepts |
| `--n_rules` | Configures the number of fuzzy rules |
| `--label_set {2way,3way,6way}` | Selects the classification label scheme |
| `--class_weight balanced` | Enables balanced class weighting |
| `--lambda_kd 0` | Disables knowledge distillation |
| `--amp true` | Enables automatic mixed precision |

**Note:** Optional unanchored concepts (`--n_free N`) hurt generalisation in the synthetic study.

---

