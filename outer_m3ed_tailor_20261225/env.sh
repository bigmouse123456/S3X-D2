set -eu
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 CUDA_CACHE_DISABLE=1
export DS=utt
case "$1" in
2) export CUDA_VISIBLE_DEVICES=GPU-121c6939-1f0e-3736-b254-b60d417101b3 ;;
0) export CUDA_VISIBLE_DEVICES=GPU-c85f7f80-4ce9-2fc6-54d0-8d3962c9135b ;;
*) exit 2 ;;
esac
shift
exec /home/lyz/.conda/envs/carat/bin/python -Bu "$@"
