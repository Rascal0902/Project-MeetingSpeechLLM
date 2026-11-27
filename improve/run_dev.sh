#!/bin/bash
# DEV runs that fix every test setting (GPU except steps 5 and 7):
#   1. System A: course decoding vs. decoding-fix variants (Nemotron dev RTTM)
#   2. pick the A variant with the lowest dev cpWER -> improve/exp/A_fix_flags.txt
#   3. A with the oracle dev RTTM (course decoding and chosen fix)
#   4. course System B on dev (Nemotron and oracle RTTM)
#   5. B re-mapping (improve/b_realign.py) on the v2 dev output: modes tag / turn / hybrid
#      (lambda 0.1, 0.2, 0.35, 0.5); the lowest dev cpWER is printed last
#   6. chunked-summary dev check (improve/summarize_chunked.py)
#   7. dev cpWER / WER of steps 1-4 -> improve/exp/scores/dev_wer.json
# Inputs: improve/exp/diar/nemotron_dev (run_diar.sh), improve/data (prepare_dev_refs.py);
# step 5 needs B_v2.seglst.json / B_v2.raw.jsonl from run_v2.sh.
# Outputs: improve/exp/hyp/dev/*.seglst.json; HYP_OUT redirects the step-5 files.
# Usage: bash improve/run_dev.sh
echo "PGID $$"
PY=/home/rascal/anaconda3/envs/xai610/bin/python
R=/home/rascal/Desktop/workspace/XAI610
cd $R/code/run || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
H=$R/improve/exp/hyp/dev; mkdir -p $H
D=$R/improve/exp/diar/nemotron_dev; DR=$R/improve/data/dev_ref.seglst.json
t() { echo "[$(date '+%F %T')] $*"; }

# 1. A decoding variants
t "A_base (course script)"; $PY transcribe_meeting.py --system A --ckpt $R/checkpoints/stage1 --rttm_dir $D \
   --meetings data/dev.meetings.txt --out $H/A_base.seglst.json
t "A_fix (max_len 20, tok 6/s, no-repeat 4)"; $PY $R/improve/transcribe_meeting.py --system A --ckpt $R/checkpoints/stage1 --rttm_dir $D \
   --meetings data/dev.meetings.txt --out $H/A_fix.seglst.json --max_len 20 --tok_per_sec 6 --no_repeat_ngram 4
t "A_fix_nonrng (max_len 20, tok 6/s)"; $PY $R/improve/transcribe_meeting.py --system A --ckpt $R/checkpoints/stage1 --rttm_dir $D \
   --meetings data/dev.meetings.txt --out $H/A_fix_nonrng.seglst.json --max_len 20 --tok_per_sec 6

# 2. pick the A variant
FIX=$(CUDA_VISIBLE_DEVICES= $PY $R/improve/pick_a_variant.py $DR \
  "$H/A_fix.seglst.json::--max_len 20 --tok_per_sec 6 --no_repeat_ngram 4" \
  "$H/A_fix_nonrng.seglst.json::--max_len 20 --tok_per_sec 6")
t "chosen A decoding fix (dev): $FIX"; echo "$FIX" > $R/improve/exp/A_fix_flags.txt

# 3. A with oracle RTTM
A="$PY $R/improve/transcribe_meeting.py --system A --ckpt $R/checkpoints/stage1 --meetings data/dev.meetings.txt"
t "A_base oracle (dev, course script)"; $PY transcribe_meeting.py --system A --ckpt $R/checkpoints/stage1 --rttm_dir $R/improve/data/ref_rttm_dev \
   --meetings data/dev.meetings.txt --out $H/A_oracle_base.seglst.json
t "A_fix oracle (dev)"; $A --rttm_dir $R/improve/data/ref_rttm_dev --out $H/A_oracle_fix.seglst.json $FIX

# 4. course B
t "B_base (dev, course script)"; $PY transcribe_meeting.py --system B --ckpt $R/checkpoints/stage2 --rttm_dir $D \
   --meetings data/dev.meetings.txt --out $H/B_base.seglst.json
t "B_base oracle (dev, course script)"; $PY transcribe_meeting.py --system B --ckpt $R/checkpoints/stage2 --rttm_dir $R/improve/data/ref_rttm_dev \
   --meetings data/dev.meetings.txt --out $H/B_oracle_base.seglst.json

# 5. B re-mapping mode / lambda (CPU)
t "B re-mapping (dev)"
HO=${HYP_OUT:-$H}; mkdir -p $HO
RA="$PY $R/improve/b_realign.py --hyp $H/B_v2.seglst.json --raw $H/B_v2.raw.jsonl --rttm_dir $D"
$RA --mode tag  --out $HO/B_v2_retag.seglst.json
$RA --mode turn --out $HO/B_v2_return.seglst.json
V=("$H/B_v2.seglst.json::none" "$HO/B_v2_retag.seglst.json::tag" "$HO/B_v2_return.seglst.json::turn")
for l in 0.1 0.2 0.35 0.5; do
  $RA --mode hybrid --lam $l --out $HO/B_v2_hy$l.seglst.json
  V+=("$HO/B_v2_hy$l.seglst.json::hybrid --lam $l")
done
# per-variant dev cpWER on stderr, best variant on stdout
CUDA_VISIBLE_DEVICES= $PY $R/improve/pick_a_variant.py $DR "${V[@]}" 2> >(grep -v WARNING >&2)

# 6. chunked summary
t "chunked summary (dev, ref transcripts)"; $PY $R/improve/summarize_chunked.py --lora $R/checkpoints/summary_lora \
   --ref $R/improve/data/dev_summary_ref.jsonl --out $R/improve/exp/summ/dev_chunked.jsonl

# 7. scoring
t "dev scoring"; CUDA_VISIBLE_DEVICES= $PY $R/improve/eval_wer_fixed.py --ref $DR --json_out $R/improve/exp/scores/dev_wer.json --hyp \
   A_base=$H/A_base.seglst.json A_fix=$H/A_fix.seglst.json A_fix_nonrng=$H/A_fix_nonrng.seglst.json \
   A_oracle_base=$H/A_oracle_base.seglst.json A_oracle_fix=$H/A_oracle_fix.seglst.json \
   B_base=$H/B_base.seglst.json B_oracle_base=$H/B_oracle_base.seglst.json 2>/dev/null
t done
