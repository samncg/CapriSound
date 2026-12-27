#!/bin/bash
# big.sh takedir lora [batch] [minutes]: generate a few hours of speech, score it, repeat until every line is done. Restarts after a crash and continues where it stopped.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1; D=$1; L=$2; B=${3:-48}; M=${4:-240}; P=${PY:-python}; G=$(basename $D); bad=0
for r in $(seq 1 40); do
  g=work/logs/$G.gen$r.log; $P -u scripts/gen.py $D/jobs.jsonl $D --lora $L --bs $B --maxmin $M > $g 2>&1; sleep 4
  if ! grep -aqE "GEN DONE|GEN PAUSED" $g; then bad=$((bad+1)); B=$((B*3/4)); echo "round $r: generation stopped early, continuing with smaller batches ($B)"; [ $bad -ge 6 ] && break; sleep 8; continue; fi
  for k in 1 2 3; do c=work/logs/$G.score$r.$k.log; $P -u scripts/score.py $D --mos --maxerr 0.1 > $c 2>&1; grep -aq "SCORE DONE" $c && break; sleep 8; done
  echo "round $r done $(date +%H:%M): $(wc -l < $D/made.jsonl) made, $(wc -l < $D/scored.jsonl) scored"; grep -aq "GEN DONE" $g && break
done
echo "TAKE DONE"
