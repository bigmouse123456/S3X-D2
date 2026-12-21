# Evaluation output

~~~text
Set text_config.num_hidden_layers: 6.
Set visual_config.num_hidden_layers: 4.
Set audio_config.num_hidden_layers: 4.
[NoHMG_R2a 768-d] total=1,780,103 | adapter_only=789,889 (vs Full 1,538,177 -> 48.6% saved!) | beta_head=990,214
[NoHMG s=1 VAL] lams={'0': 0.32, '1': 0.26, '2': 0.26} | w*=0.50
[NoHMG s=2] ep 06 | val fix6=52.01/30.56 best=50.60@ep6
[NoHMG s=2] ep 12 | val fix6=52.10/30.69 best=50.74@ep9
[NoHMG s=2] ep 18 | val fix6=52.09/30.83 best=50.82@ep18
[NoHMG s=2] trained in 273.6s (best ep=18)
[NoHMG s=2 VAL] lams={'0': 0.3, '1': 0.26, '2': 0.26} | w*=0.50
[NoHMG s=3] ep 06 | val fix6=51.93/30.51 best=50.63@ep6
[NoHMG s=3] ep 12 | val fix6=51.89/30.62 best=50.66@ep8
[NoHMG s=3] ep 18 | val fix6=51.94/30.54 best=50.66@ep8
[NoHMG s=3] trained in 291.8s (best ep=8)
[NoHMG s=3 VAL] lams={'0': 0.32, '1': 0.26, '2': 0.26} | w*=0.50
[NoHMG VAL] selected alpha=0.23 (val Macro=34.230)
[LOCKED] 8 files written to nohmg_768/LOCK.json

=== 768-d UNALIGNED CARAT: NoHMG_R2a (-48.6% M1/M2 adapter params, ZERO HMG/4th-stream/MI-CL) vs FULL ===
  --- Level A: R2a+kNN solo (@0.25) ---
    Full_R2a   | Mi:54.583 | Ma:34.478 | Multi:53.790 | FP:4400.3 | FP_p:5093.8 | Co:25.949
    NoHMG_R2a  | Mi:54.459 | Ma:33.942 | Multi:53.133 | FP:4263.9 | FP_p:4789.6 | Co:24.510
    NoHMG - Full ΔMicro  : -0.124 [-0.260, +0.005]
    NoHMG - Full ΔMacro  : -0.536* [-0.722, -0.376]
    NoHMG - Full ΔFP_pair: -304.222* [-357.528, -256.939]
  --- Level B: +M3+M4a (_q) ---
    Full_R2a   | Mi:55.425 | Ma:36.191 | Multi:55.489 | FP:4369.1 | FP_p:4910.7 | Co:27.058
    NoHMG_R2a  | Mi:55.326 | Ma:35.621 | Multi:54.903 | FP:4234.8 | FP_p:4607.6 | Co:25.780
    NoHMG - Full ΔMicro  : -0.098* [-0.199, -0.005]
    NoHMG - Full ΔMacro  : -0.570* [-0.715, -0.436]
    NoHMG - Full ΔFP_pair: -303.111* [-350.168, -260.554]
  --- Level C: +M3+M4a+M4b (Full-C) ---
    Full_R2a   | Mi:55.463 | Ma:37.018 | Multi:55.656 | FP:4366.1 | FP_p:4897.6 | Co:27.462
    NoHMG_R2a  | Mi:55.390 | Ma:36.646 | Multi:55.136 | FP:4230.1 | FP_p:4592.1 | Co:26.257
    NoHMG - Full ΔMicro  : -0.073 [-0.161, +0.015]
    NoHMG - Full ΔMacro  : -0.372* [-0.505, -0.252]
    NoHMG - Full ΔFP_pair: -305.500* [-352.954, -262.443]

[ALL DONE] total 602.3s
~~~
