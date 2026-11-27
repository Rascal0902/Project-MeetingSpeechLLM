#!/bin/bash
# TEST decodes of the final System A (GPU) with the dev-chosen decoding flags
# (improve/exp/A_fix_flags.txt from run_dev.sh): A_fix on the Nemotron RTTM and
# A_oracle_fix on the oracle RTTM, then their cpWER / WER.
# Outputs: improve/exp/hyp/test/A_fix.seglst.json, A_oracle_fix.seglst.json,
#          improve/exp/scores/test_improved_wer.json (final scoring: run_final.sh)
# Usage: bash improve/run_test.sh
echo "PGID $$"
PY=/home/rascal/anaconda3/envs/xai610/bin/python
R=/home/rascal/Desktop/workspace/XAI610
cd $R/code/run || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
H=$R/improve/exp/hyp/test; mkdir -p $H; REF=data/manifests/test/ref.seglst.json
t() { echo "[$(date '+%F %T')] $*"; }
FIX=$(cat $R/improve/exp/A_fix_flags.txt); t "A flags (dev-chosen): $FIX"
A="$PY $R/improve/transcribe_meeting.py --system A --ckpt $R/checkpoints/stage1"
t "A_fix (test, Nemotron raw)"; $A --rttm_dir exp/diar/nemotron --out $H/A_fix.seglst.json $FIX
t "A_fix oracle (test)"; $A --rttm_dir data/ref_rttm --out $H/A_oracle_fix.seglst.json $FIX
t "test scoring"; CUDA_VISIBLE_DEVICES= $PY $R/improve/eval_wer_fixed.py --ref $REF --json_out $R/improve/exp/scores/test_improved_wer.json --hyp \
   A_fix=$H/A_fix.seglst.json A_oracle_fix=$H/A_oracle_fix.seglst.json 2>/dev/null
t done
