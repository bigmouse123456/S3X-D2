> 历史实验记录。路径已简化，文中提及的文件包括未发布的本地研究材料。最终九组指标请以 results 目录的索引为准。

## Table 1. Multi-label emotion recognition under six missing-modality conditions.

**A. MOSEI with frozen features and 768-dimensional text inputs**

| Model | Base | Local + q | Causal + q | With reranking |
|:---|---:|---:|---:|---:|
| CARAT (U) | 54.583 / 34.478 | 55.000 / 35.329 | 55.425 / 36.191 | 55.463 / 37.018 |
| CARAT (A) | 52.919 / 33.521 | 53.160 / 33.892 | 53.541 / 34.341 | 53.555 / 35.051 |
| LDDU (U) | 53.410 / 35.385 | 53.721 / 35.441 | 54.195 / 36.353 | 54.161 / 36.796 |
| LDDU (A) | 52.534 / 35.409 | 52.612 / 35.275 | 53.174 / 35.971 | 53.171 / 36.103 |

**B. Causal + q relative to Base**

| Model | ΔMicro [95% CI] | ΔMacro [95% CI] | ΔFalse pairs |
|:---|---:|---:|---:|
| CARAT (U) | +0.842 [+0.447, +1.238] | +1.713 [+1.159, +2.263] | -183.1\* |
| CARAT (A) | +0.622 [+0.425, +0.842] | +0.820 [+0.557, +1.092] | -158.8\* |
| LDDU (U) | +0.785 [+0.517, +1.064] | +0.968 [+0.552, +1.351] | -66.2 |
| LDDU (A) | +0.640 [+0.454, +0.838] | +0.563 [+0.260, +0.851] | +13.9 |

**C. End-to-end fine-tuning at threshold 0.25**

| Dataset and model | B0 | B1 | B2 | B3 | B4 |
|:---|---:|---:|---:|---:|---:|
| MOSEI CARAT | 51.800 / 28.137 | 51.932 / 28.447 | 52.335 / 28.874 | 52.556 / 29.192 | 52.541 / 28.943 |
| MOSEI LDDU | 52.096 / 28.422 | 52.219 / 29.050 | 52.668 / 29.773 | 52.302 / 29.215 | 52.678 / 29.764 |
| M³ED LDDU | 49.293 / 23.156 | 50.716 / 24.601 | 50.838 / 25.283 | 51.339 / 27.002 | 50.905 / 25.463 |

A and C report Micro-F1 / Macro-F1 (percent), averaged over three seeds and six masks. U and A denote unaligned and aligned features. Panel A uses C1, Minimal and M1M3 as the respective bases for unaligned CARAT, aligned CARAT and both LDDU settings. The final column adds exploratory count-preserving reranking. Panel C uses separately fine-tuned, bidirectional models. B0 is native, B1 adds context, B2 adds retrieval to B1, and B3 uses attention with residual fusion, and B4 uses label-specific dynamic gates. M³ED uses 11 test dramas. Stars mark nominal paired 95 percent intervals excluding zero (2,000 source-group resamples).

## Table 2. Reconstruction, context and decoding on unaligned MOSEI CARAT.

**A. Successive configurations and two alternative decoding rules**

| Configuration | Reference | Micro | Macro | ΔMicro | ΔMacro | False pairs |
|:---|---:|---:|---:|---:|---:|---:|
| Original CARAT | -- | 43.364 | 31.807 | -- | -- | 16067.5 |
| C0 with random masking | Orig | 51.704 | 26.221 | +8.340\* | -5.586\* | 2879.8 |
| M1 + M2 (Minimal) | C0 | 53.604 | 33.482 | +1.900\* | +7.261\* | 5326.9 |
| C1 retrieval, classifier only | Minimal | 53.999 | 33.608 | +0.395\* | +0.126 | 4972.7 |
| C1 with donor voting | C1 head | 54.583 | 34.478 | +0.584\* | +0.870\* | 5093.8 |
| C1 + M3, threshold 0.25 | C1 | 55.402 | 36.256 | +0.819\* | +1.778\* | 5014.4 |
| M4a count matching (q) | M3 | 55.425 | 36.191 | +0.023 | -0.065\* | 4910.7 |
| M4b constrained reranking | M4a | 55.463 | 37.018 | +0.039 | +0.827\* | 4897.6 |
| M4b Macro-only selection | M4a | 51.255 | 41.663 | -4.170\* | +5.472\* | 4902.6 |

**B. Component effects relative to the full row**

| Component | Solo ΔMicro | Solo ΔMacro | Stack ΔMicro | Stack ΔMacro |
|:---|---:|---:|---:|---:|
| Full Minimal | 53.604 | 33.482 | 54.999 | 35.915 |
| M1 w/o retrieval | -1.450\* | -4.162\* | -0.405\* | -0.296\* |
| M1 w/o learned reranking | -0.318\* | -0.530\* | -0.084 | -0.011 |
| M2 w/o donor stream | -0.044 | -0.097 | -0.049 | -0.227\* |
| M2 w/o linear estimate | -0.212\* | -0.528\* | -0.070 | -0.267\* |
| M2 w/o EMA alignment | -0.171\* | -0.116 | -0.092\* | -0.025 |

**C. Causal + q minus each context control**

| Reference | ΔMicro [95% CI] | ΔMacro [95% CI] |
|:---|---:|---:|
| Local + q | +0.424 [+0.217, +0.630] | +0.862 [+0.529, +1.170] |
| Context disabled | +0.716 [+0.414, +1.040] | +1.313 [+0.962, +1.664] |
| Cross-video permutation | +0.932 [+0.661, +1.227] | +1.666 [+1.337, +1.994] |

Original CARAT and C0 each use a single checkpoint. Later rows average three seeds. Panel B reports full scores in its first row and changes below. Solo uses 0.25. Stack adds M3 and count matching to each Minimal variant with its own validation fit. Panel C uses the main C1 system. Disabling or permuting history holds weights and thresholds fixed. EMA denotes the exponential moving average teacher. Stars mark nominal paired 95 percent intervals excluding zero (2,000 source-group resamples).

## Table 3. Source controls, ranking and threshold effects.

**A. Matched training runs with count matching (Micro-F1)**

| Dataset | Local | Random past | Nearest past | Nearest minus random [95% CI] |
|:---|---:|---:|---:|---:|
| CARAT (U) | 55.029 | 55.379 | 55.273 | -0.106 [-0.224, +0.005] |
| CARAT (A) | 53.171 | 53.527 | 53.669 | +0.142 [+0.007, +0.270] |
| LDDU (U) | 53.647 | 54.220 | 54.233 | +0.013 [-0.072, +0.093] |
| M³ED | 50.455 | 50.774 | 51.169 | +0.395 [-0.118, +0.823] |

**B. Main causal model and fixed-count diagnostics**

| Model | vs. shuffle | vs. Local | Fixed-K ΔMicro [95% CI] | ΔTrue pairs [95% CI] |
|:---|---:|---:|---:|---:|
| CARAT (U) | +0.932\* | +0.424\* | +0.221 [+0.043, +0.401] | +17.50 [+7.33, +28.06] |
| CARAT (A) | +0.519\* | +0.380\* | +0.092 [+0.010, +0.181] | +8.28 [+3.44, +14.00] |
| LDDU (U) | +0.765\* | +0.473\* | +0.178 [+0.049, +0.315] | +2.28 [-4.72, +9.17] |
| LDDU (A) | +0.614\* | +0.562\* | +0.121 [+0.032, +0.209] | +4.72 [-0.39, +10.11] |

**C. Count matching minus the same fused model at 0.25**

| Model | ΔMicro | ΔFalse positives | ΔFalse pairs |
|:---|---:|---:|---:|
| CARAT (U) | +0.023 | -45.8\* | -103.7\* |
| CARAT (A) | +0.031 | -167.7\* | -393.2\* |
| LDDU (U) | -0.011 | +100.3\* | +222.9\* |
| LDDU (A) | +0.013 | -133.1\* | -276.1\* |

Panel A uses a single random draw per seed. Panel B uses separately fitted heads on the same MOSEI videos. In B, the first two differences are Micro-F1 changes relative to ten cross-video permutations and Local + q. Both fixed-K columns compare against Base at its own per-utterance count. Panel C changes only the threshold. For N utterances with mean label count μ and population variance v, predicted pairs total N(v + μ² − μ)/2. Stars mark nominal paired 95 percent intervals excluding zero (2,000 source-group resamples).
