# Evaluation output

~~~text
[lock verified] c1_context: 28 files intact
[lock verified] ablations: 43 files intact

=== TABLE 1: 3-WAY CALIBRATION ABLATION (0.25 vs Label-Count _q vs Pair-Count _p) ===
  Ctx_Feat   Uncal(0.25)    | mi:55.316(+0.733) | multi:55.777(+1.987) | over:44.99(+1.98) | fp:4487.9(+87.6) | fp_pair:5158.9(+65.2) | co:27.766(+1.817) | ntco:20.818(+0.824)
  Ctx_Feat   Label-Cnt(_q)  | mi:55.399(+0.816) | multi:55.561(+1.771) | over:43.95(+0.94) | fp:4375.9(-24.4) | fp_pair:4911.5(-182.3) | co:27.103(+1.153) | ntco:20.059(+0.065)
  Ctx_Feat   Pair-Cnt(_p)   | mi:55.384(+0.801) | multi:55.819(+2.029) | over:44.90(+1.89) | fp:4467.7(+67.4) | fp_pair:5115.9(+22.1) | co:27.790(+1.840) | ntco:20.941(+0.947)
  Ctx_Label  Uncal(0.25)    | mi:55.327(+0.745) | multi:55.733(+1.943) | over:44.82(+1.81) | fp:4448.0(+47.7) | fp_pair:5026.1(-67.7) | co:27.407(+1.458) | ntco:19.977(-0.017)
  Ctx_Label  Label-Cnt(_q)  | mi:55.342(+0.759) | multi:55.590(+1.799) | over:44.27(+1.26) | fp:4390.6(-9.7) | fp_pair:4886.9(-206.8) | co:26.927(+0.977) | ntco:19.802(-0.191)
  Ctx_Label  Pair-Cnt(_p)   | mi:55.322(+0.740) | multi:55.949(+2.159) | over:45.51(+2.50) | fp:4517.6(+117.3) | fp_pair:5165.9(+72.1) | co:27.938(+1.989) | ntco:21.081(+1.087)

=== TABLE 2: COMPONENT ABLATIONS (NATURAL 0.25 & PAIR-CAL _p vs C1 & vs FULL) ===
  Ctx_Label        | 0.25 mi:55.327(+0.745) fp_p:-67.7 | _p mi:55.322(+0.740) co:27.938 fp_p:+72.1 | FK tp:+17.33[+6.1,+28.6]
  Lbl_MeanPool     | 0.25 mi:55.349(+0.766) fp_p:-69.1 | _p mi:55.319(+0.736) co:28.014 fp_p:+102.4 | FK tp:+18.72[+7.7,+29.9] | vsFull(_p) mi:-0.004[-0.05,+0.05] FK_tp:+1.39[-0.4,+3.1]
  Lbl_NoMeta       | 0.25 mi:55.320(+0.737) fp_p:-58.3 | _p mi:55.324(+0.741) co:27.949 fp_p:+72.1 | FK tp:+17.44[+6.2,+28.6] | vsFull(_p) mi:+0.001[-0.01,+0.02] FK_tp:+0.11[-0.5,+0.8]
  Lbl_NoMask       | 0.25 mi:55.306(+0.723) fp_p:+223.6 | _p mi:55.342(+0.760) co:27.867 fp_p:+63.4 | FK tp:+17.89[+8.8,+27.9] | vsFull(_p) mi:+0.020[-0.14,+0.19] FK_tp:+0.56[-4.8,+6.7]
  Lbl_NoAuxLoss    | 0.25 mi:55.328(+0.746) fp_p:-2.0 | _p mi:55.345(+0.762) co:28.034 fp_p:+71.3 | FK tp:+19.00[+7.7,+30.3] | vsFull(_p) mi:+0.023[-0.03,+0.07] FK_tp:+1.67[-0.6,+4.0]
  Lbl_NoDeltaMLP   | 0.25 mi:55.321(+0.739) fp_p:-118.8 | _p mi:55.304(+0.721) co:27.735 fp_p:+72.7 | FK tp:+16.22[+6.8,+25.6] | vsFull(_p) mi:-0.018[-0.14,+0.11] FK_tp:-1.11[-5.5,+3.3]
  Lbl_WithOverlap  | 0.25 mi:55.261(+0.678) fp_p:-101.3 | _p mi:55.285(+0.702) co:28.043 fp_p:+73.6 | FK tp:+18.56[+6.7,+31.1] | vsFull(_p) mi:-0.037[-0.14,+0.07] FK_tp:+1.22[-2.8,+4.9]
  Ctx_Feat         | 0.25 mi:55.316(+0.733) fp_p:+65.2 | _p mi:55.384(+0.801) co:27.790 fp_p:+22.1 | FK tp:+23.50[+13.7,+34.0]
  Feat_MeanPool    | 0.25 mi:55.293(+0.711) fp_p:+114.3 | _p mi:55.344(+0.761) co:27.798 fp_p:+25.3 | FK tp:+23.72[+13.4,+34.4] | vsFull(_p) mi:-0.040[-0.09,+0.01] FK_tp:+0.22[-1.7,+2.1]
~~~
