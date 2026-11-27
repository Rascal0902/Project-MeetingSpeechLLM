#!/bin/bash
# v2 speaker-aware Stage 2 (additive speaker-slot embedding): train, decode dev, and decode the
# oracle dev and test only if the dev cpWER improves on course B.
# Outputs: checkpoints/stage2_act_v2, improve/exp/hyp/{dev,test}/B_v2*, B_oracle_v2* (+ .raw.jsonl)
# Usage: bash improve/run_v2.sh
echo "PGID $$"
PY=/home/rascal/anaconda3/envs/xai610/bin/python
R=/home/rascal/Desktop/workspace/XAI610
cd $R/code/run || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
t() { echo "[$(date '+%F %T')] $*"; }
CK=$R/checkpoints/stage2_act_v2; HD=$R/improve/exp/hyp/dev; HT=$R/improve/exp/hyp/test
t "train v2"; t0=$SECONDS
$PY $R/improve/train_stage2_act.py --init $R/checkpoints/stage1 --act_mode embed --act_lr 1e-3 \
  --train data/manifests/stage2_train.jsonl --train_rttm $R/improve/exp/diar/nemotron_train \
  --dev data/manifests/stage2_dev.jsonl --dev_rttm $R/improve/exp/diar/nemotron_dev \
  --out_dir $CK --batch_size 4 --grad_accum 4 || { t "train FAILED"; exit 1; }
t "train done ($(( (SECONDS - t0) / 60 )) min)"
B="$PY $R/improve/transcribe_meeting.py --system B --act --act_mode embed --ckpt $CK"
t "B_v2 dev (Nemotron raw)"; $B --meetings data/dev.meetings.txt --rttm_dir $R/improve/exp/diar/nemotron_dev \
   --out $HD/B_v2.seglst.json --raw_out $HD/B_v2.raw.jsonl
S=$(CUDA_VISIBLE_DEVICES= $PY $R/improve/pick_a_variant.py $R/improve/data/dev_ref.seglst.json "$HD/B_v2.seglst.json::x" 2>&1 >/dev/null | awk '{print $4}')
t "B_v2 dev cpWER $S (course B dev 74.52)"
if awk "BEGIN{exit !($S < 73.5)}"; then
  t "dev improved -> oracle dev + test"
  $B --meetings data/dev.meetings.txt --rttm_dir $R/improve/data/ref_rttm_dev --out $HD/B_oracle_v2.seglst.json
  $B --rttm_dir exp/diar/nemotron --out $HT/B_v2.seglst.json --raw_out $HT/B_v2.raw.jsonl
  $B --rttm_dir data/ref_rttm --out $HT/B_oracle_v2.seglst.json --raw_out $HT/B_oracle_v2.raw.jsonl
else
  t "no dev gain -> test not run"
fi
t done
