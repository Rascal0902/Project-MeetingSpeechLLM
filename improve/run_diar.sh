#!/bin/bash
# Nemotron 3 Diarization (course script, unchanged config) on the dev and train meetings.
# dev RTTM: dev tuning (run_dev.sh); train RTTM: speaker activity for Stage 2 (run_v2.sh).
# Outputs: improve/exp/diar/nemotron_{dev,train}/*.rttm
# Usage: bash improve/run_diar.sh
PYN=/home/rascal/anaconda3/envs/xai610-nemo/bin/python
R=/home/rascal/Desktop/workspace/XAI610
cd $R/code/run || exit 1
export TOKENIZERS_PARALLELISM=false
echo "[$(date '+%F %T')] start dev"
$PYN diarize_nemotron.py --wav_dir data/wav --meetings data/dev.meetings.txt --out_dir $R/improve/exp/diar/nemotron_dev
echo "[$(date '+%F %T')] start train"
$PYN diarize_nemotron.py --wav_dir data/wav --meetings data/manifests/train_meetings.txt --out_dir $R/improve/exp/diar/nemotron_train
echo "[$(date '+%F %T')] done"
