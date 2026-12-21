# Evaluation output

~~~text
[LOCKS VERIFIED] slim_v2 & s3x_donor_attn intact!

=== S3-X + Lightweight 4th-Stream DonorAttn (+29,600 params) vs S3-X + Q0 ===
  Fused mAP-Macro: S3-X = 40.481 | S3-X+DonorAttn = 40.496 (+0.015)

  --- 1) Independent Recalibration (Q0C) ---
    Micro    | S3-X: 55.358 | +DonorAttn: 55.415 | Δ:+0.057 [-0.049, +0.169]
    Macro    | S3-X: 36.806 | +DonorAttn: 36.500 | Δ:-0.306* [-0.470, -0.113]
    Multi    | S3-X: 55.208 | +DonorAttn: 55.841 | Δ:+0.633* [+0.488, +0.786]
    CoRec    | S3-X: 26.558 | +DonorAttn: 27.894 | Δ:+1.336* [+1.073, +1.609]
    NT_Co    | S3-X: 18.264 | +DonorAttn: 21.115 | Δ:+2.850* [+2.389, +3.317]
    Rare_F1  | S3-X:  6.334 | +DonorAttn:  4.498 | Δ:-1.836* [-2.278, -1.396]
    TP_pair  | S3-X:863.389 | +DonorAttn:906.833 | Δ:+43.444* [+33.388, +54.557]
    FP_pair  | S3-X:4667.611 | +DonorAttn:5096.833 | Δ:+429.222* [+376.667, +489.171]

  --- 2) Fixed S3-X Calibration Params ---
    Micro    | S3-X: 55.358 | +DonorAttn: 55.378 | Δ:+0.020 [-0.053, +0.094]
    Macro    | S3-X: 36.806 | +DonorAttn: 36.990 | Δ:+0.184* [+0.085, +0.287]
    Multi    | S3-X: 55.208 | +DonorAttn: 55.566 | Δ:+0.358* [+0.266, +0.455]
    CoRec    | S3-X: 26.558 | +DonorAttn: 27.234 | Δ:+0.677* [+0.519, +0.843]
    NT_Co    | S3-X: 18.264 | +DonorAttn: 19.652 | Δ:+1.388* [+1.101, +1.690]
    Rare_F1  | S3-X:  6.334 | +DonorAttn:  6.262 | Δ:-0.072 [-0.240, +0.112]
    TP_pair  | S3-X:863.389 | +DonorAttn:885.389 | Δ:+22.000* [+15.999, +28.724]
    FP_pair  | S3-X:4667.611 | +DonorAttn:4836.056 | Δ:+168.444* [+143.778, +198.057]

  --- 3) Fixed S3-X Params & Fixed-K ---
    Micro    | S3-X: 55.358 | +DonorAttn: 55.354 | Δ:-0.004 [-0.042, +0.033]
    Macro    | S3-X: 36.806 | +DonorAttn: 36.875 | Δ:+0.069* [+0.014, +0.127]
    Multi    | S3-X: 55.208 | +DonorAttn: 55.273 | Δ:+0.064* [+0.016, +0.112]
    CoRec    | S3-X: 26.558 | +DonorAttn: 26.633 | Δ:+0.075* [+0.007, +0.144]
    NT_Co    | S3-X: 18.264 | +DonorAttn: 18.408 | Δ:+0.144* [+0.017, +0.274]
    Rare_F1  | S3-X:  6.334 | +DonorAttn:  6.342 | Δ:+0.008 [-0.114, +0.135]
    TP_pair  | S3-X:863.389 | +DonorAttn:865.833 | Δ:+2.444* [+0.222, +4.779]
    FP_pair  | S3-X:4667.611 | +DonorAttn:4665.167 | Δ:-2.444* [-4.779, -0.222]
~~~
