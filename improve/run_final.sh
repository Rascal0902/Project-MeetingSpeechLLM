#!/bin/bash
# Final TEST numbers, CPU only: System-B re-mapping and scoring of every final cpWER / WER.
#   0. tcORC re-scoring of the course A/B outputs + perfect-hypothesis floor -> exp/scores/test_baseline_wer.json
#   1. final B        = v2 B output re-mapped on the Nemotron RTTM (b_realign.py, hybrid, lambda 0.2)
#   2. final B-oracle = the same on the oracle RTTM
#   3. eval_wer_fixed.py of A_fix, A_oracle_fix, B_v2, B_oracle_v2 and both re-mapped B -> exp/scores/test/*.json
# Inputs: GPU decodes of run_test.sh (A_fix, A_oracle_fix) and run_v2.sh (B_v2, B_oracle_v2 + .raw.jsonl).
# HYP_OUT / RES_OUT redirect the outputs (default: the stored files, which get overwritten).
# Usage: [HYP_OUT=dir RES_OUT=dir] bash improve/run_final.sh
set -e
PY=/home/rascal/anaconda3/envs/xai610/bin/python
R=/home/rascal/Desktop/workspace/XAI610
cd $R/code/run
H=$R/improve/exp/hyp/test
HO=${HYP_OUT:-$H}; RO=${RES_OUT:-$R/improve/exp/scores}; mkdir -p $HO $RO/test
REF=data/manifests/test/ref.seglst.json
t() { echo "[$(date '+%F %T')] $*"; }

t "tcORC re-scoring of the course outputs (+ perfect-hypothesis floor)"
CUDA_VISIBLE_DEVICES= $PY $R/improve/eval_wer_fixed.py --floor --rttm_dir data/ref_rttm --ref $REF \
  --hyp A=exp/hyp/A.seglst.json A_oracle=exp/hyp/A_oracle.seglst.json \
        B=exp/hyp/B.seglst.json B_oracle=exp/hyp/B_oracle.seglst.json \
  --json_out $RO/test_baseline_wer.json 2>/dev/null

t "final B: re-map v2 tags on the Nemotron timeline (hybrid, lambda 0.2)"
$PY $R/improve/b_realign.py --hyp $H/B_v2.seglst.json --rttm_dir exp/diar/nemotron \
  --raw $H/B_v2.raw.jsonl --mode hybrid --lam 0.2 --out $HO/B_v2_hy0.2.seglst.json
t "final B-oracle: same on the oracle RTTM"
$PY $R/improve/b_realign.py --hyp $H/B_oracle_v2.seglst.json --rttm_dir data/ref_rttm \
  --raw $H/B_oracle_v2.raw.jsonl --mode hybrid --lam 0.2 --out $HO/B_oracle_v2_hy0.2.seglst.json

score() {  # name hyp
  t "score $1"
  CUDA_VISIBLE_DEVICES= $PY $R/improve/eval_wer_fixed.py --ref $REF --hyp $1=$2 \
    --json_out $RO/test/$1.json 2>/dev/null
}
score A_fix             $H/A_fix.seglst.json
score A_oracle_fix      $H/A_oracle_fix.seglst.json
score B_v2              $H/B_v2.seglst.json
score B_oracle_v2       $H/B_oracle_v2.seglst.json
score B_v2_hy0.2        $HO/B_v2_hy0.2.seglst.json
score B_oracle_v2_hy0.2 $HO/B_oracle_v2_hy0.2.seglst.json
t done
