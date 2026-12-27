#!/bin/bash
# eval.sh ckpt outdir [eval_student options]: speak the held-out lines, score them, print one table
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1; C=$1; D=$2; shift 2; mkdir -p "$D"; P=${PY:-python}
$P scripts/eval_student.py $C $D "$@" 2>&1 | grep -aE "lines,|Error" ; $P scripts/score.py $D --mos --maxerr 0.3 --minsim 0 2>&1 | grep -aE "DONE|Error"; $P scripts/summ.py $D lang
