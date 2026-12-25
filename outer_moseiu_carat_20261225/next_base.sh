set -eu
cd "$(dirname "$0")"
while true; do
  used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$used" -lt 100 ]; then dev=0; break; fi
  free=$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)
  if [ "$free" -gt 8500 ]; then dev=2; break; fi
  sleep 10
done
echo "gpu $dev" >base5.log
bash env.sh "$dev" vectorized.py 4 >>base5.log 2>&1
tail -n 2 base5.log
