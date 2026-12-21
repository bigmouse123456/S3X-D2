# Research workspace and data contracts

The main reusable interface is in [core.py](s3x_all_matrix/core.py). The benchmark drivers are supplied for reference and depend on separately prepared research artifacts. For a portable decoder-only run see [evaluate.py](evaluate.py).

## Adapter training

Use one dictionary per split. Each contains CPU tensors named features, zero and labels. The first two have shape [N, 3, L, D] in T/A/V order with D = 256 in the reference settings. The zero tensor stores the backbone response to zero input. Labels are binary [N, L]. Pass an aligned training group array to exclude donors from the same video or drama. At least 16 eligible training rows are required for every query.

```python
from pathlib import Path
from s3x_all_matrix import core

# train, valid, backbone and train_groups are supplied by the caller.
device = "cuda:0"
bank = core.build_m1_bank_and_donors(
    train, valid, valid, device, train_gids=train_groups
)
def make_model():
    return core.LdduS3X(backbone, hidden=256, labels=train["labels"].shape[1])

validation, count = core.train_s3x_3seed(
    make_model, None, train, valid, bank, Path("outputs/lddu"), device
)
```

The example uses validation for the placeholder lookup until the model and configuration are frozen. Build a fresh bank with the test split for final inference. CaratS3X takes a backend exposing the frozen model as its model attribute. TailorS3X takes a TAILOR model with a cross_classifier. The context branch is trained separately. The core 64-dimensional context variant consumes T, A, V, y, nb_idx and nb_val. The historical 128-dimensional variant in final_clean uses label-specific backbone features.

## External files for original experiments

Use this repository as the research project root. Some scripts use sibling directories. Put external assets beside the checkout, or configure S3X_WORKSPACE for the main training drivers. The audit scripts retain the original sibling layout.

- CARAT_experiments/mmsa_bert768_u2_20261203_run1/{aligned,unaligned}/ with the checkpoints, cache and probs subdirectories. The expected filenames are in run_mosei768.py.
- CARAT_experiments/hyper_p1_u2_paper_ablation_3seed_20261129_run1/source_code/ with the compatible CARAT U2 implementation and model configurations. Earlier project code is available in [CARAT-improved](https://github.com/bigmouse123456/CARAT-improved). Check model and configuration compatibility before loading weights.
- LDDU/ and TAILOR/ external source trees, the MOSEI label.csv and processed features, and datasets/M3ED/official/annotation.json.
- At project root, mo_{train,valid,test}.npz and utt_{train,valid,test}.npz containing y, g and aligned feature arrays T, A, V. M³ED also needs utterance id. Split order must match the cached features, label metadata and context outputs.

The MOSEI driver is s3x_all_matrix/run_mosei768.py. For aligned TAILOR use paper_final_9cell/run_aligned_tailor768_clean.py. For M³ED use s3x_all_matrix/run_m3ed.py for backbone predictions followed by paper_final_9cell/run_m3ed_strict_causal.py for strict context and final evaluation. These GPU scripts assume the appropriate backbone caches, projections, native weights, C0 and context predictions exist. Training from raw media, private preprocessed caches and historical results are outside this release. Use only trusted checkpoint and pickle files.

## Research analysis

The analysis drivers retain historical file names for archived runs. Their inputs include validation and test prediction files, per-cell configuration files, baseline bundles and historical control arms. They cannot regenerate an unavailable run from a hash. For example, decoder_slim_nine/experiment.py defines the expected input paths in paths(), including the B_standard bridge for unaligned CARAT. Dataset-specific audit scripts may additionally require older comparison runs. The optional bootstrap mAP implementation can be compiled locally on Linux.

```bash
c++ -O3 -shared -fPIC -fopenmp s3x_all_matrix_audit/ap.cpp -o s3x_all_matrix_audit/ap.so
```

The visualization directory contains the calculations and plotting scripts. Once the matched experiment outputs are present, run data.py, history.py and recon.py in that directory before render.sh. Plotting uses Matplotlib, Pillow, Noto Sans CJK, librsvg, Cairo and pdfunite. The example plots are computed from local inputs. No sample IDs or transcripts are embedded in the source.
