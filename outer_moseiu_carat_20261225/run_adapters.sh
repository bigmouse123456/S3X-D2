set -eu
cd "$(dirname "$0")"
jobs=()
for k in 0 1 2 3 4; do
 (
    d=fold$((k+1))
    until [ -s "$d/BASE.json" ] && [ -s "$d/b10/READY.json" ]; do sleep 5; done
    until [ "$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 11500 ]; do sleep 5; done
    bash env.sh 2 adapters.py "$k" >"$d/adapters.log" 2>&1
 ) &
 jobs+=("$!")
done
for j in "${jobs[@]}"; do wait "$j"; done
