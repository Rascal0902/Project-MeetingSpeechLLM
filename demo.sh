#!/bin/bash
# Quick demo (~3 min, GPU): final System A on one test meeting (default IS1009a) with the Nemotron RTTM.
# Prints the first lines of the speaker-attributed transcript, the reference and the meeting's scores.
# Outputs: XAI610/demo_out/
# Usage: bash demo.sh [MEETING]        (meetings: code/run/data/test.meetings.txt)
set -e
M=${1:-IS1009a}
R=/home/rascal/Desktop/workspace/XAI610
PY=/home/rascal/anaconda3/envs/xai610/bin/python
OUT=$R/demo_out; mkdir -p $OUT
cd $R/code/run
echo "$M" > $OUT/meetings.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
echo "[demo] transcribing $M (System A, Nemotron RTTM) ..."
flock /home/rascal/Desktop/workspace/.gpu.lock $PY $R/improve/transcribe_meeting.py --system A --ckpt $R/checkpoints/stage1 \
  --rttm_dir exp/diar/nemotron --meetings $OUT/meetings.txt --out $OUT/$M.A.seglst.json \
  $(cat $R/improve/exp/A_fix_flags.txt) > $OUT/$M.log 2>&1
$PY - "$M" "$OUT" <<'EOF'
import json, sys
m, out = sys.argv[1], sys.argv[2]
ref = [s for s in json.load(open("data/manifests/test/ref.seglst.json")) if s["session_id"] == m]
json.dump(ref, open(f"{out}/{m}.ref.seglst.json", "w"))
hyp = sorted(json.load(open(f"{out}/{m}.A.seglst.json")), key=lambda s: s["start_time"])
print(f"--- model output, first 15 of {len(hyp)} segments ---")
for s in hyp[:15]:
    print(f'{s["start_time"]:7.1f}s  {s["speaker"]:>12}: {s["words"]}')
print("--- reference, first 8 segments ---")
for s in sorted(ref, key=lambda s: s["start_time"])[:8]:
    print(f'{s["start_time"]:7.1f}s  {s["speaker"]:>12}: {s["words"]}')
EOF
echo "--- score for this one meeting (all 16 test meetings: A cpWER 30.18) ---"
CUDA_VISIBLE_DEVICES= $PY $R/improve/eval_wer_fixed.py --ref $OUT/$M.ref.seglst.json --hyp A=$OUT/$M.A.seglst.json 2>/dev/null
