# Evaluation output

~~~text
[lock verified] All 5 M1/M2 ablation LOCK.json intact!

=== TABLE 1: MACRO MODULE BUILD-UP (Unaligned 768-d CARAT, 3 Seeds, 6 Missing Avg) ===
  1_Orig_CARAT       | Mi:43.364 | Ma:31.807 | Multi:52.585 | FP:9405.5 | FP_p:16067.5 | Co:40.367 | NT_Co:54.650
  2_C0_U2_RM         | Mi:51.704 | Ma:26.221 | Multi:46.165 | FP:3466.2 | FP_p:2879.8 | Co:15.529 | NT_Co:2.850 | step dMi:+8.340* dMa:-5.586*
  3_M1M2_Minimal     | Mi:53.604 | Ma:33.482 | Multi:52.733 | FP:4510.1 | FP_p:5326.9 | Co:25.558 | NT_Co:19.577 | step dMi:+1.900* dMa:+7.261*
  4_M1M2_kNN_C1      | Mi:54.583 | Ma:34.478 | Multi:53.790 | FP:4400.3 | FP_p:5093.8 | Co:25.949 | NT_Co:19.994 | step dMi:+0.978* dMa:+0.996*
  5_Plus_M3_Causal   | Mi:55.402 | Ma:36.256 | Multi:55.619 | FP:4414.9 | FP_p:5014.4 | Co:27.363 | NT_Co:20.226 | step dMi:+0.819* dMa:+1.778*
  6_Plus_M4a_Cal_q   | Mi:55.425 | Ma:36.191 | Multi:55.489 | FP:4369.1 | FP_p:4910.7 | Co:27.058 | NT_Co:20.038 | step dMi:+0.023 dMa:-0.065*
  7_Plus_M4b_Rerank  | Mi:51.255 | Ma:41.663 | Multi:54.373 | FP:4677.3 | FP_p:4902.6 | Co:27.310 | NT_Co:21.310 | step dMi:-4.170* dMa:+5.472*

=== TABLE 2: M1 & M2 COMPONENT ABLATIONS (Standalone @0.25 & Stacked +M3+M4a vs Full_M1M2) ===
  --- STANDALONE (@0.25) ---
    Full_M1M2        | Mi:53.604 | Ma:33.482 | Multi:52.733 | FP_p:5326.9
    M1_NoRerank      | Mi:53.286 | Ma:32.952 | Multi:52.212 | FP_p:5238.6 | vsFull dMi:-0.318*[-0.52,-0.11] dMa:-0.530*[-0.80,-0.25]
    M1_NoRetrieval   | Mi:52.154 | Ma:29.319 | Multi:51.254 | FP_p:4765.5 | vsFull dMi:-1.450*[-2.07,-0.85] dMa:-4.162*[-4.89,-3.38]
    M2_No4thStream   | Mi:53.560 | Ma:33.385 | Multi:52.543 | FP_p:5238.6 | vsFull dMi:-0.044[-0.14,+0.05] dMa:-0.097[-0.21,+0.01]
    M2_NoCrossBase   | Mi:53.392 | Ma:32.954 | Multi:52.184 | FP_p:5243.4 | vsFull dMi:-0.212*[-0.37,-0.05] dMa:-0.528*[-0.78,-0.31]
    M2_NoEMA_Align   | Mi:53.433 | Ma:33.366 | Multi:52.544 | FP_p:5260.6 | vsFull dMi:-0.171*[-0.31,-0.03] dMa:-0.116[-0.30,+0.08]
  --- STACKED (+M3 Causal + M4a _q) ---
    Full_M1M2        | Mi:54.999 | Ma:35.915 | Multi:54.994 | FP_p:4927.1
    M1_NoRerank      | Mi:54.916 | Ma:35.904 | Multi:55.020 | FP_p:5002.4 | vsFull dMi:-0.084[-0.18,+0.02] dMa:-0.011[-0.15,+0.13]
    M1_NoRetrieval   | Mi:54.594 | Ma:35.619 | Multi:55.215 | FP_p:5275.7 | vsFull dMi:-0.405*[-0.60,-0.20] dMa:-0.296*[-0.55,-0.05]
    M2_No4thStream   | Mi:54.950 | Ma:35.688 | Multi:54.786 | FP_p:4853.8 | vsFull dMi:-0.049[-0.11,+0.01] dMa:-0.227*[-0.34,-0.13]
    M2_NoCrossBase   | Mi:54.929 | Ma:35.648 | Multi:54.739 | FP_p:4789.9 | vsFull dMi:-0.070[-0.17,+0.02] dMa:-0.267*[-0.41,-0.13]
    M2_NoEMA_Align   | Mi:54.907 | Ma:35.890 | Multi:54.776 | FP_p:4849.8 | vsFull dMi:-0.092*[-0.17,-0.01] dMa:-0.025[-0.14,+0.09]
~~~
