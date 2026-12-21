# Evaluation output

~~~text
=== SUPP 1 & 2A: CAUSAL & WINDOW SENSITIVITY (w=1,2,3,4) ON CARAT C1 (Unaligned 768-d) ===
  C1_base    | Fix6_Mi:54.583 | CoRec:25.949 | NT_Co:19.994 | FP:4400.3
  Causal_w2  | Fix6_Mi:55.395(+0.812) | CoRec:27.404(+1.454) | NT_Co:21.378(+1.384) | FP:4415.0(+14.7)
  Bidir_w1   | Fix6_Mi:55.233(+0.651) | CoRec:28.132(+2.182) | NT_Co:20.835(+0.841) | FP:4539.4(+139.1)
  Bidir_w2   | Fix6_Mi:55.316(+0.733) | CoRec:27.766(+1.817) | NT_Co:20.818(+0.824) | FP:4487.9(+87.6)
  Bidir_w3   | Fix6_Mi:55.341(+0.758) | CoRec:28.096(+2.146) | NT_Co:21.234(+1.241) | FP:4524.6(+124.2)
  Bidir_w4   | Fix6_Mi:55.397(+0.815) | CoRec:27.404(+1.454) | NT_Co:20.418(+0.424) | FP:4434.2(+33.9)

=== SUPP 2B: EMOTION CONTINUATION vs SHIFT BUCKETS & SKEWED MISSING STRESS TEST ===
  Buckets (non-empty with >=1 non-overlap nbr): Continuation=3357, Shift=449
  Local      [Continuation] | d_Mi:+0.352 | d_CoRec:+1.093 | d_FP:+83.6
  Local      [Shift       ] | d_Mi:+1.340 | d_CoRec:+1.481 | d_FP:+9.9
  Ctx_Feat   [Continuation] | d_Mi:+0.826 | d_CoRec:+1.865 | d_FP:+45.8
  Ctx_Feat   [Shift       ] | d_Mi:+0.914 | d_CoRec:+1.616 | d_FP:+14.6
  Ctx_Label  [Continuation] | d_Mi:+0.779 | d_CoRec:+1.460 | d_FP:+23.1
  Ctx_Label  [Shift       ] | d_Mi:+0.927 | d_CoRec:+1.010 | d_FP:+6.9
  Stress Local      | High-Text-Missing(80/20/20) d_Mi:+0.653 | Low-Text-Missing(20/80/80) d_Mi:+0.300
  Stress Ctx_Feat   | High-Text-Missing(80/20/20) d_Mi:+0.669 | Low-Text-Missing(20/80/80) d_Mi:+0.880
  Stress Ctx_Label  | High-Text-Missing(80/20/20) d_Mi:+0.650 | Low-Text-Missing(20/80/80) d_Mi:+0.880

=== SUPP 3: PARAMETER COUNT, VRAM & INFERENCE LATENCY ===
  Local      | params:641,670 (0.642M) | batch256:0.699ms (0.00273ms/sample) | peak_VRAM:427.4MB
  Ctx_Feat   | params:675,656 (0.676M) | batch256:1.961ms (0.00766ms/sample) | peak_VRAM:442.7MB
  Ctx_Label  | params:668,120 (0.668M) | batch256:2.024ms (0.00791ms/sample) | peak_VRAM:442.6MB
[ALL SUPP EXPERIMENTS DONE]
~~~
