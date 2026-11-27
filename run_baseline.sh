#!/usr/bin/env bash
# XAI610 course baseline (README Steps 1-4), unattended and resume-safe.
#   - a step writes code/run/exp/.done/<step> only after it exits 0 and is skipped when that
#     marker exists (delete it to rerun); a failed step does not stop independent later steps
#   - logs: XAI610/logs/<step>.log, summary: XAI610/results/baseline_results.md
# For a 16 GB GPU the Speech LLM uses batch 4 x grad_accum 4 (README 8 x 2, same effective batch 16).
# Usage: [BS=4 GA=4] bash run_baseline.sh
set -uo pipefail
ROOT=/home/rascal/Desktop/workspace/XAI610
RUN=$ROOT/code/run
LOG=$ROOT/logs
RES=$ROOT/results
DONE=$RUN/exp/.done
PY=/home/rascal/anaconda3/envs/xai610/bin/python        # training / eval env
PYN=/home/rascal/anaconda3/envs/xai610-nemo/bin/python  # NeMo env (Step 1 only)
BS=${BS:-4}; GA=${GA:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
mkdir -p "$LOG" "$RES" "$DONE" "$RUN/exp/hyp"
cd "$RUN" || exit 1
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/run_baseline.log"; }
ok()  { [ -f "$DONE/$1" ]; }

say "starting"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 30 >> "$LOG/gpu_usage.csv" 2>/dev/null &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

# step NAME CMD... : skip if done, else run, log, time, mark
step() {
  local name=$1; shift
  if ok "$name"; then say "skip $name (done)"; return 0; fi
  say "start $name"; local t0=$SECONDS
  if { echo "=== $(date "+%F %T") $*"; "$@"; } >> "$LOG/$name.log" 2>&1; then  # append: keep logs of earlier attempts
    echo "$(( (SECONDS - t0) / 60 ))" > "$DONE/$name"; say "done $name ($(( (SECONDS - t0) / 60 )) min)"
  else
    say "FAILED $name (exit $?, see logs/$name.log)"; return 1
  fi
}

# ---- 0. data (normally already prepared on CPU) ----
if [ ! -s data/manifests/test/summary_ref.jsonl ]; then
  step download bash download_ami.sh data 60
  step prepare  "$PY" prepare_data.py --ann_dir data/ami_annotations --wav_dir data/wav \
                --out_dir data/manifests --num_train_meetings 60
fi

# Training steps (2, 4a) run before diarization (1); the results do not depend on the order.

# ---- 2. Speech LLM: Stage 1 (projector) -> Stage 2 (projector + LoRA) ----
step stage1 "$PY" train_speech_llm.py --stage 1 --train data/manifests/stage1_train.jsonl \
            --dev data/manifests/stage1_dev.jsonl --out_dir $ROOT/checkpoints/stage1 --batch_size $BS --grad_accum $GA
ok stage1 && step stage2 "$PY" train_speech_llm.py --stage 2 --init $ROOT/checkpoints/stage1 \
            --train data/manifests/stage2_train.jsonl --dev data/manifests/stage2_dev.jsonl \
            --out_dir $ROOT/checkpoints/stage2 --batch_size $BS --grad_accum $GA

# ---- 4a. summary LoRA training (text only) ----
step summary_train "$PY" train_summary.py --train data/manifests/summary_train.jsonl --out_dir $ROOT/checkpoints/summary_lora

# ---- 1. diarization + DER ----
step diarize "$PYN" diarize_nemotron.py --wav_dir data/wav --meetings data/test.meetings.txt \
             --out_dir exp/diar/nemotron
ok diarize && step der "$PY" eval_der.py --ref_dir data/ref_rttm --uem_dir data/ref_uem \
             --hyp_dir exp/diar/nemotron --meetings data/test.meetings.txt

# ---- 3. meeting transcription: A (Stage-1 ckpt) / B (Stage-2 ckpt) x Nemotron / oracle RTTM ----
REF=data/manifests/test/ref.seglst.json
for sys in A B; do
  ck=$ROOT/checkpoints/stage1; [ $sys = B ] && ck=$ROOT/checkpoints/stage2
  ckstep=stage1; [ $sys = B ] && ckstep=stage2
  for diar in nemotron oracle; do
    if [ $diar = nemotron ]; then rttm=exp/diar/nemotron; out=exp/hyp/$sys.seglst.json; need=diarize
    else rttm=data/ref_rttm; out=exp/hyp/${sys}_oracle.seglst.json; need=$ckstep; fi
    ok $ckstep && ok $need && step transcribe_${sys}_$diar "$PY" transcribe_meeting.py --system $sys \
        --ckpt $ck --rttm_dir $rttm --out $out
    ok transcribe_${sys}_$diar && step cpwer_${sys}_$diar "$PY" eval_cpwer.py --ref $REF --hyp $out
  done
done

# ---- 4b. summaries + ROUGE-L / BERTScore on ref / A / B ----
HYPS=(); for sys in A B; do
  if ok transcribe_${sys}_nemotron; then HYPS+=("$sys=exp/hyp/$sys.seglst.json")
  elif ok transcribe_${sys}_oracle; then HYPS+=("${sys}_oracle=exp/hyp/${sys}_oracle.seglst.json"); fi
done
ok summary_train && step summary_eval "$PY" summarize_eval.py --lora $ROOT/checkpoints/summary_lora \
    --ref data/manifests/test/summary_ref.jsonl --hyp "${HYPS[@]}" --out exp/summaries.jsonl

# ---- collect metrics ----
{
  echo "# XAI610 baseline results"
  echo "Generated $(date '+%F %T') by run_baseline.sh (GPU: RTX 5060 Ti 16 GB; Speech LLM batch $BS x accum $GA)."
  echo; echo "## Step 1: DER (Nemotron 3 Diarization, collar 0, overlap included)"
  grep -h "TOTAL DER" "$LOG/der.log" 2>/dev/null || echo "(not available)"
  echo; echo "## Step 2: Speech LLM training (best dev loss)"
  for s in stage1 stage2; do echo "- $s: $(grep -h '== epoch' "$LOG/$s.log" 2>/dev/null | tr '\n' ';')"; done
  echo; echo "## Step 3: cpWER / WER (attribution = cpWER - WER)"
  echo "| System | Diarization | result |"; echo "|---|---|---|"
  for sys in A B; do for diar in nemotron oracle; do
    echo "| $sys | $diar | $(grep -h 'cpWER' "$LOG/cpwer_${sys}_$diar.log" 2>/dev/null | tail -1) |"; done; done
  echo; echo "## Step 4: Summarization (ROUGE-L, BERTScore-F1)"
  grep -h "ROUGE-L" "$LOG/summary_eval.log" 2>/dev/null || echo "(not available)"
  echo; echo "## Step wall time (min)"
  for f in "$DONE"/*; do [ -f "$f" ] && echo "- $(basename "$f"): $(cat "$f")"; done
  echo; echo "## Peak GPU memory during run (MiB, whole GPU incl. display)"
  awk -F', ' 'NR>1{gsub(/ MiB/,"",$2); if($2+0>m)m=$2+0} END{print m+0}' "$LOG/gpu_usage.csv" 2>/dev/null
  echo; echo "## Failed steps"; grep -h FAILED "$LOG/run_baseline.log" || echo "none"
} > "$RES/baseline_results.md"
say "finished; results in results/baseline_results.md"
