#!/bin/bash
# The whole training on Google Colab. usage: bash scripts/cloud.sh setup | train | test NAME | listen FOLDER... | import | more LANGS TAKES FIRST | decoder | export NAME | status
# Every finished step is copied to Google Drive (Capricorn/state) and restored by "setup", so a disconnect costs only the step that was running. Nothing is ever deleted.
cd "$(dirname "$0")/.." || exit 1; D=${CAP_DRIVE:-/content/drive/MyDrive/Capricorn}; S="$D/state"; P=${PY:-python}; export PYTHONIOENCODING=utf-8; mkdir -p work/logs work/data work/eval listen "$S"
save() { for x in "$@"; do [ -e "$x" ] && find "$x" -type f | while read -r f; do mkdir -p "$S/$(dirname "$f")"; cp "$f" "$S/$f.part" && mv -f "$S/$f.part" "$S/$f"; done; done; }      # whole file first, then swap it in
watch() { while kill -0 $1 2>/dev/null; do sleep ${EVERY:-60}; tr '\r' '\n' < $2 | grep -a . | tail -1 | cut -c1-170; done; wait $1; }                                                    # one line a minute
stage() { n=$1; shift; [ -f work/$n/last.pt ] && { echo "$n is already trained"; return 0; }; echo "== $n $(date +%H:%M)"; $P -u scripts/train.py work/$n "$@" --val 1000 --real work/real.pt --kana $(cat work/kana.txt) > work/logs/$n.log 2>&1 & watch $! work/logs/$n.log
  grep -aq "TRAIN DONE" work/logs/$n.log || { echo "$n FAILED"; tail -15 work/logs/$n.log; exit 1; }; for q in work/$n/s*.pt; do save "$q"; done; save work/$n/last.pt work/logs/$n.log; }
case $1 in
setup)
  pip install -q --no-deps transformers==4.57.3 tokenizers==0.22.2 huggingface_hub==0.36.2 speechbrain==1.1.2 voxcpm==2.0.3 "utmosv2 @ git+https://github.com/sarulab-speech/UTMOSv2.git@cc2700db57bb83ee13dc31ebe1b868c254e15d09" || exit 1
  pip install -q einops sentencepiece safetensors librosa soundfile hyperpyyaml timm==1.0.32 pypinyin==0.56.0 wetext==0.2.1 pyopenjtalk-plus==0.4.1.post11 onnx onnxruntime onnxscript || exit 1
  $P scripts/cloud_models.py || exit 1
  [ -f work/lora1.pt ] || { unzip -p "$D/capricorn_a100.zip" work/lora.pt > work/lora1.pt && echo "ready: her adapted big model"; }
  cp -ru "$S/." . 2>/dev/null; $P scripts/cloud_check.py ;;
train)                                                                                       # 1 language from the full mix, 2 her steady voice, 3 only the steadiest readings
  X=""; Y=""; [ -f work/data/pickC.pt ] && X=work/data/pickC.pt; [ -f work/data/strictC.pt ] && Y=work/data/strictC.pt
  stage c1 --data work/data/pool0.pt work/data/take0.pt work/data/take2ja.pt work/data/take2.pt --steps 7000
  stage c2 --init work/c1/last.pt --data work/data/pick2.pt $X --steps 7000 --save 3500
  stage c3 --init work/c2/last.pt --data work/data/strict.pt $Y --steps 2500 --lr 4e-5
  echo "TRAINING FINISHED" ;;
test)                                                                                        # test c2 | test c2:s3500 (halfway weights) | test c3 work/codec1.pt (with the tuned decoder)
  n=${2%%:*}; k=last; [ "$n" != "$2" ] && k=${2#*:}; o=$n; [ $k != last ] && o=$n-$k; [ -n "$3" ] && o=${o}-tuned
  for j in plain kata; do echo "== test $o $j"; bash scripts/eval.sh work/$n/$k.pt work/eval/${o}_$j --takes 2 --ja $j ${3:+--codec $3} 2>&1 | cut -c1-200; done
  $P -u scripts/voices.py work/eval/${o}_plain work/eval/${o}_kata > work/logs/voices_$o.log 2>&1 || tail -5 work/logs/voices_$o.log; $P scripts/steady.py work/eval/${o}_plain work/eval/${o}_kata 2>&1 | grep -vi warn | tee work/logs/steady_$o.txt; save work/eval/${o}_plain work/eval/${o}_kata work/logs/steady_$o.txt ;;
listen) shift; r=$(date +%H%M); $P scripts/mk_rows.py work/rows_$r.json "$@" --seed $r && $P scripts/mk_listen.py listen/listening_$r.html work/rows_$r.json && cp listen/listening_$r.html "$D/" && save work/rows_$r.json work/rows_${r}_key.json && echo "in Google Drive: Capricorn/listening_$r.html (key: work/rows_${r}_key.json, do not tell before the answers are in)" ;;
import) $P scripts/colab_in.py --src "$D/results"; bash "$0" use takeC ;;                    # the speech made on Colab earlier (Capricorn/results/takeC_*.zip)
use)
  t=$2; for k in 1 2 3; do $P -u scripts/score.py work/$t --mos --maxerr 0.1 > work/logs/score_$t.log 2>&1; grep -aq "SCORE DONE" work/logs/score_$t.log && break; done; tail -1 work/logs/score_$t.log; $P -u scripts/voices.py work/$t > work/logs/voices_$t.log 2>&1; tail -1 work/logs/voices_$t.log
  N=""; for x in work/takeC work/more*; do [ -f $x/voices.npz ] && N="$N $x"; done; A="work/take0 work/take2ja work/take2 $N"
  $P scripts/pick.py work/pickC.txt $A --share .2 | tail -9; $P scripts/pick.py work/strictC.txt $A --share .08 | grep -E "kept|DONE"
  $P -u scripts/prep.py work/data/pickC.pt $N --ids work/pickC.txt | tail -2; $P -u scripts/prep.py work/data/strictC.pt $N --ids work/strictC.txt | tail -1; $P -u scripts/prep.py work/data/sound.pt $N | tail -1
  save work/pickC.txt work/strictC.txt work/data/pickC.pt work/data/strictC.pt ;;
more)                                                                                        # new readings with the big model, e.g. more ja,zh 4 20
  t=work/more$4; [ -f $t/jobs.jsonl ] || $P scripts/mk_more.py $t --langs $2 --takes $3 --first $4 || exit 1
  bash scripts/big.sh $t work/lora1.pt ${BS:-72} 150 & b=$!
  while kill -0 $b 2>/dev/null; do sleep 300; mkdir -p "$S/$t"; cp -u $t/*.flac "$S/$t/" 2>/dev/null; for f in jobs made scored; do [ -f $t/$f.jsonl ] && grep -a '}$' $t/$f.jsonl > "$S/$t/$f.jsonl"; done; tail -qn1 $(ls -t work/logs/more$4.* | head -1) | cut -c1-160; done; wait $b; bash "$0" use more$4 ;;
decoder)                                                                                     # needs sound on disk: run import (or more) first in this session
  [ -f work/data/sound.pt ] || { echo "Run: bash scripts/cloud.sh import"; exit 1; }
  $P -u scripts/codec_ft.py work/codec1.pt --data work/data/sound.pt --steps 30000 --minutes ${MIN:-90} --hours 2.5 > work/logs/codec1.log 2>&1 & watch $! work/logs/codec1.log; grep -a "held-out" work/logs/codec1.log | sed -n '1p;$p' | cut -c1-200; save work/codec1.pt work/logs/codec1.log ;;
export)
  mkdir -p out app/model; c=base; [ -f work/codec1.pt ] && c=work/codec1.pt
  $P scripts/onnx_build.py work/$2/last.pt out/voice.onnx --mix best --calib work/data/calib.pt --check work/data/check.pt --threads 2 && $P scripts/onnx_codec.py $c out/sound.onnx --check work/data/check.pt && cp out/*.onnx app/model/ && (cd app && $P -m unittest discover -s tests 2>&1 | tail -4); save out ;;
status) ls -la "$S/work" "$D/results" 2>/dev/null; for f in $(ls -t work/logs/*.log 2>/dev/null | head -3); do echo "-- $f"; tr '\r' '\n' < $f | grep -a . | tail -2 | cut -c1-180; done ;;
*) sed -n 2,3p "$0" ;;
esac
