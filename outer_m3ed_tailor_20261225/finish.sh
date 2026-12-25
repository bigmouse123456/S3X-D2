set -eu
cd "$(dirname "$0")"
for k in 1 2 3 4 5; do
    until [ -s "fold$k/READY.json" ]; do sleep 5; done
done
bash env.sh 2 evaluate.py >eval.log 2>&1
bash env.sh 2 summary.py >summary.log 2>&1
tail -16 summary.log
