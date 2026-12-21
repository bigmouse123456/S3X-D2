# S3-X + D2

Dual-level recovery for multi-label emotion recognition with missing modalities. This research code targets CARAT, LDDU and TAILOR on unaligned and aligned CMU-MOSEI (768-dimensional text) and utterance-level M³ED.

[中文说明](README.zh-CN.md) · [Training and calibration](s3x_all_matrix/core.py) · [D2 decoder](decoder_slim_nine/decoder.py) · [Tests](tests/test_method.py)

## Results

[Main table and 95% intervals](results/s3x_all_matrix_audit/cross_review/unified_nine.csv) · [Experiments and ablations](results/) · [Gemini visualizations](results/paper_figures/visualizations/) · [D2 figures in English](results/visual_study_d2/D2_en.pdf) · [Download index](results/FILES.csv)

The unified nine-setting comparison uses three seeds and six missing-modality conditions. D2 improves Macro-F1 over D1 in all nine settings at fixed per-utterance label counts. Micro-F1 declines on the three M³ED settings. [Paired differences](results/decoder_slim_nine/paired.csv) are reported as the indicated arm minus the reference. Older variants and 300-dimensional experiments are archived separately from the main table.

![Missing modalities across three MOSEI backbones](results/paper_figures/visualizations/viz1_missing_conditions.png)

## Start on CPU

Use Python 3.10 and install a compatible PyTorch build. The reference environment used PyTorch 2.7.1, NumPy 1.26.4 and scikit-learn 1.5.2.

```bash
python -m pip install -r requirements.txt
python evaluate.py --demo
python -m unittest discover -s tests -v
```

The demo generates synthetic probabilities, fits the calibration on validation data, writes a temporary configuration and SHA-256 manifest, then compares D1 and D2 on a held-out split. Its scores are illustrative. Tests cover training-group exclusions, a reconstruction loss backward pass, masked text in the 64-dimensional context head, causal neighbors, fixed cardinality and pair accounting.

## Method

1. **Retrieve and reconstruct.** Fit regularized multiview CCA on the training split. Average visible-view cosine scores and retrieve 16 donors, excluding the query video or drama during training. A ridge-initialized linear map reconstructs missing features. A label vote uses the same neighbors.
2. **Use past context.** A parallel branch pools up to two eligible earlier utterances from the same video or dialogue. The current modality mask applies to the history. A learned per-label gate scales a residual in logit space.
3. **Decode at a fixed count.** Blend predictions with validation-selected weights. D1 calibrates one threshold per seed and input condition to match the validation positive count of the retrieval branch at 0.25. D2 keeps the resulting count for each utterance and uses a frequency-adjusted score to choose the labels.

```text
K = count(p > threshold)
score = logit(p) - alpha * logit(training_frequency)
D2 = top K labels by score
```

The count constraint preserves the number of possible pairs for each utterance relative to D1. It gives no guarantee that a particular swap is correct. There are no added attention layers in the recovery components. The underlying backbones may use attention.

## Evaluate your own probabilities

```bash
python evaluate.py --train data/train.npz --valid data/valid.npz \
  --test data/test.npz --out outputs/run-01
```

Supply NumPy archives without pickled objects. Keep the label order and seed order consistent and use disjoint source groups for the splits. The output directory must be new.

| Field | Splits | Shape | Meaning |
|---|---|---|---|
| y | train, valid, test | N × L | Binary labels |
| core | valid, test | S × 6 × N × L | S3-X classification probabilities |
| knn | valid, test | 6 × N × L | Shared neighbor vote probabilities |
| context | valid, test | S × 6 × N × L | Context branch probabilities |
| g | test | N | Video or drama group identifiers |

The six conditions are **TA, TV, AV, T, A, V**, in that order. Letters denote visible inputs. Each split can have its own N. The original experiments use S = 3, L = 6 for MOSEI or 7 for M³ED. The CLI saves config.json, LOCK.json and metrics.json. It computes a paired 2,000-draw group bootstrap with seed 126. The historical audit also includes a multinomial draw variant for the unaligned CARAT cell.

## Research drivers

The repository includes code, aggregate results and diagnostic figures with two anonymized examples. Full training requires the user to obtain the datasets and backbone implementations, prepare split-aligned feature caches and provide compatible checkpoints. No raw media, transcripts, per-example prediction archives, trained weights, historical manifests or third-party backbone source trees are distributed. The CPU demo and unit tests are self-contained after installing dependencies. Running the original nine experiments requires the additional research workspace described below.

| Path | Purpose |
|---|---|
| [s3x_all_matrix](s3x_all_matrix/) | CCA retrieval, model adapters, EMA distillation, U2 masking, optimization, calibration and inference |
| [final_clean](final_clean/) and [tailor_dual](tailor_dual/) | Original MOSEI context variants and TAILOR integration |
| [paper_final_9cell](paper_final_9cell/) | Final aligned TAILOR driver and strict M³ED dialogue/time filtering |
| [decoder_slim_nine](decoder_slim_nine/) | D0–D5 decoder experiments. D2 corresponds to Q0C |
| [decoder_slim_review](decoder_slim_review/) | Independent metric and paired interval checks |
| [s3x_all_matrix_audit](s3x_all_matrix_audit/) | Grouped statistics, matched retrieval/history controls and nine-setting diagnostics |
| [equal_fp_budget_eval](equal_fp_budget_eval/) and [equal_fp_budget_audit](equal_fp_budget_audit/) | Validation-matched false-positive and false-pair budgets |
| [visual_study_d2](visual_study_d2/) | Bilingual plots, joint t-SNE, inference interventions and label-pair diagnostics |

### Local research workspace

Use a fresh checkout for running historical drivers. They write experiment artifacts alongside the scripts and some reuse existing checkpoints. The core API accepts in-memory tensors and does not require this directory layout. See [the cache contract](WORKSPACE.md) for details.

The archived code uses the original M1/M2/M3/M4 names. The first two correspond to the combined retrieval and reconstruction branch. The aligned TAILOR and strict M³ED drivers supersede preliminary runs. Final M³ED evaluation uses annotation turn order and non-overlap checks, not the preliminary row-based context. Validation settings for alpha are selected separately per setting. D5 is exploratory.

### References

- [CARAT, Peng et al.](https://arxiv.org/abs/2312.10201)
- [LDDU, Huang et al.](https://aclanthology.org/2025.findings-acl.1238/)
- [TAILOR, Zhang et al.](https://arxiv.org/abs/2201.05834)

Obtain datasets and external repositories from their respective owners under the applicable terms.
