#!/bin/bash
# Summaries of the improved transcripts with the course summarize_eval.py (method unchanged), dev then test.
# Outputs: improve/exp/summ/dev_summaries.jsonl, test_summaries_improved.jsonl
# Usage: bash improve/run_summ.sh
echo "PGID $$"
PY=/home/rascal/anaconda3/envs/xai610/bin/python
R=/home/rascal/Desktop/workspace/XAI610
cd $R/code/run || exit 1
export TOKENIZERS_PARALLELISM=false
HD=$R/improve/exp/hyp/dev; HT=$R/improve/exp/hyp/test; mkdir -p $R/improve/exp/summ
echo "[$(date '+%F %T')] dev"
$PY summarize_eval.py --lora $R/checkpoints/summary_lora --ref $R/improve/data/dev_summary_ref.jsonl \
  --hyp A_base=$HD/A_base.seglst.json B_base=$HD/B_base.seglst.json A_fix=$HD/A_fix.seglst.json B_final=$HD/B_v2_hy0.2.seglst.json \
  --out $R/improve/exp/summ/dev_summaries.jsonl
echo "[$(date '+%F %T')] test"
$PY summarize_eval.py --lora $R/checkpoints/summary_lora --ref data/manifests/test/summary_ref.jsonl \
  --hyp A_fix=$HT/A_fix.seglst.json B_final=$HT/B_v2_hy0.2.seglst.json \
  --out $R/improve/exp/summ/test_summaries_improved.jsonl
echo "[$(date '+%F %T')] done"
