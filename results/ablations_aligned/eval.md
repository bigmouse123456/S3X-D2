# Evaluation output

~~~text
[lock verified] aligned_context/LOCK.json: 64 files intact
[lock verified] ablations_aligned/LOCK.json: 43 files intact

=== ALIGNED CARAT: 3-WAY CALIBRATION ABLATION ===
  Ctx_Feat   Uncal(0.25)    | mi:53.514(+0.595) | multi:54.221(+1.424) | over:47.38(+1.52) | fp:4837.0(+34.8) | fp_pair:5667.3(-29.1) | co:26.951(+1.160) | ntco:18.053(-0.075)
  Ctx_Feat   Label-Cnt(_q)  | mi:53.595(+0.676) | multi:54.053(+1.256) | over:46.50(+0.65) | fp:4739.3(-62.9) | fp_pair:5453.5(-242.9) | co:26.106(+0.316) | ntco:18.063(-0.065)
  Ctx_Feat   Pair-Cnt(_p)   | mi:53.577(+0.658) | multi:54.350(+1.553) | over:47.49(+1.63) | fp:4843.8(+41.6) | fp_pair:5674.8(-21.6) | co:26.853(+1.063) | ntco:18.975(+0.848)
  Ctx_Label  Uncal(0.25)    | mi:53.711(+0.792) | multi:54.527(+1.730) | over:47.65(+1.79) | fp:4852.3(+50.1) | fp_pair:5739.2(+42.8) | co:27.545(+1.755) | ntco:18.603(+0.475)
  Ctx_Label  Label-Cnt(_q)  | mi:53.783(+0.864) | multi:54.339(+1.542) | over:46.72(+0.87) | fp:4750.6(-51.6) | fp_pair:5491.8(-204.6) | co:26.652(+0.861) | ntco:18.849(+0.721)
  Ctx_Label  Pair-Cnt(_p)   | mi:53.726(+0.807) | multi:54.610(+1.813) | over:47.74(+1.89) | fp:4861.2(+59.0) | fp_pair:5731.4(+35.0) | co:27.395(+1.605) | ntco:19.625(+1.497)

=== ALIGNED CARAT: COMPONENT ABLATIONS (0.25 & _p vs Base & vs FULL) ===
  Ctx_Label        | 0.25 mi:53.711(+0.792) fp_p:+42.8 | _p mi:53.726(+0.807) co:27.395 fp_p:+35.0 | FK tp:+13.61[+5.4,+22.9]
  Lbl_MeanPool     | 0.25 mi:53.809(+0.890) fp_p:+43.9 | _p mi:53.839(+0.920) co:26.999 fp_p:-38.6 | FK tp:+13.72[+5.9,+22.5] | vsFull(_p) mi:+0.113[+0.01,+0.21] FK_tp:+0.11[-3.0,+3.3]
  Lbl_NoMeta       | 0.25 mi:53.707(+0.788) fp_p:+45.8 | _p mi:53.730(+0.811) co:27.380 fp_p:+28.8 | FK tp:+12.50[+4.7,+21.2] | vsFull(_p) mi:+0.004[-0.02,+0.03] FK_tp:-1.11[-2.0,-0.2]
  Lbl_NoMask       | 0.25 mi:53.710(+0.792) fp_p:-161.4 | _p mi:53.744(+0.825) co:27.313 fp_p:+22.7 | FK tp:+16.39[+8.1,+26.2] | vsFull(_p) mi:+0.018[-0.09,+0.13] FK_tp:+2.78[-0.5,+6.1]
  Lbl_NoAuxLoss    | 0.25 mi:53.739(+0.820) fp_p:-76.2 | _p mi:53.779(+0.860) co:26.913 fp_p:-23.6 | FK tp:+12.11[+4.4,+20.0] | vsFull(_p) mi:+0.053[-0.05,+0.16] FK_tp:-1.50[-5.2,+1.9]
  Lbl_NoDeltaMLP   | 0.25 mi:53.466(+0.547) fp_p:-34.6 | _p mi:53.487(+0.568) co:26.790 fp_p:+33.4 | FK tp:+9.72[+2.2,+17.6] | vsFull(_p) mi:-0.239[-0.38,-0.11] FK_tp:-3.89[-7.8,+0.0]
  Lbl_WithOverlap  | 0.25 mi:53.790(+0.872) fp_p:-115.2 | _p mi:53.816(+0.897) co:26.829 fp_p:-36.1 | FK tp:+11.89[+4.4,+20.2] | vsFull(_p) mi:+0.090[-0.04,+0.23] FK_tp:-1.72[-5.7,+2.2]
  Ctx_Feat         | 0.25 mi:53.514(+0.595) fp_p:-29.1 | _p mi:53.577(+0.658) co:26.853 fp_p:-21.6 | FK tp:+12.17[+6.3,+19.3]
  Feat_MeanPool    | 0.25 mi:53.571(+0.652) fp_p:-137.6 | _p mi:53.589(+0.670) co:26.939 fp_p:-1.8 | FK tp:+13.22[+5.3,+21.6] | vsFull(_p) mi:+0.012[-0.13,+0.16] FK_tp:+1.06[-3.3,+5.4]
~~~
