# MeetingSpeechLLM

Speaker-attributed transcription and summarization of AMI meetings with a speech LLM.

XAI610 course project. The input is a full meeting recording; the output is who said what and when, plus a short
summary of the meeting. The model is a Whisper-small encoder, a projector and Qwen2.5-1.5B-Instruct with LoRA;
speaker diarization comes from Nemotron. `code/run/` is the course baseline and is unchanged; `improve/` holds our
additions on top of it.

## 1. Setup

You need an NVIDIA GPU with 16 GB or more. Two conda environments are used: `xai610` for training,
decoding and scoring, and `xai610-nemo` for the Nemotron diarization only.

```bash
# training, decoding, scoring
conda create -n xai610 python=3.12 -y
conda activate xai610
pip install torch transformers peft soundfile pyannote.metrics meeteval rouge-score bert-score

# diarization (NeMo), kept separate because of its dependencies
conda create -n xai610-nemo python=3.12 -y
conda activate xai610-nemo
pip install 'nemo-toolkit[asr]'
```

Tested on Ubuntu 22.04, NVIDIA RTX 5060 Ti (16 GB), Python 3.12, PyTorch 2.11 (CUDA 12.8), transformers 5.17, peft 0.21, meeteval 0.4.3 and
NeMo 3.1.

The shell scripts call the two environments' Pythons by absolute path (`PY`, `PYN`) and use an absolute project
root (`ROOT` / `R`). Change these lines at the top of each script if your paths differ.

The AMI data, the checkpoints and the decoded outputs are not in this repository. `run_baseline.sh` downloads and
prepares the data (`code/run/download_ami.sh`, `code/run/prepare_data.py`) and recreates the rest.

## 2. Run

```bash
bash run_baseline.sh          # course baseline: data, Stage 1/2 training, summary LoRA, diarization + DER,
                              # Systems A and B, summaries
bash improve/run_diar.sh      # Nemotron diarization of the dev and train meetings
bash improve/run_dev.sh       # dev runs that fix every test setting (System A decoding flags, course System B on dev)
bash improve/run_v2.sh        # speaker-aware Stage 2 (v2): train, decode dev, decode test if dev improves
bash improve/run_test.sh      # test decodes of the final System A
bash improve/run_summ.sh      # summaries of the improved transcripts (course summarize_eval.py)
bash improve/run_final.sh     # System B re-mapping and all final test scores (CPU)
```

Run them in this order. `run_baseline.sh` skips steps that already finished, so it can be started again after a
failure.

```bash
bash demo.sh                  # about 3 min: final System A on one test meeting (default IS1009a)
bash demo.sh ES2004b          # another test meeting (list: code/run/data/test.meetings.txt)
```

The demo prints the first lines of the speaker-attributed transcript and of the reference; outputs go to `demo_out/`.

---

## 3. Details

### 3.1 Model

```
audio ─┬─> Whisper-small encoder (frozen) ─> projector ─> Qwen2.5-1.5B-Instruct + ASR LoRA ─> "<spk1> ... <spk2> ..."
       └─> Nemotron diarization (frozen) ─> who spoke when ─> merge ─> Qwen2.5-1.5B + summary LoRA ─> summary
```

- Stage 1 trains the projector only; Stage 2 trains the projector and the LoRA adapters.
- Only the encoder of Whisper-small is used; the Whisper decoder is not.
- The summary LoRA is trained on text only (`code/run/train_summary.py`).

### 3.2 System A and System B

- System A (cascade): the meeting is cut at the diarization segments and the Stage-1 model transcribes each
  segment. The speaker of each segment comes from the diarization.
- System B (joint): the Stage-2 model transcribes 30-second windows and writes speaker tags (`<spk1>`, `<spk2>`,
  ...) itself. The tags are then mapped to the diarization speakers.

### 3.3 What `improve/` changes

The course files in `code/run/` are not modified; improved versions are copies under `improve/`.

- System A: decoding fixes (maximum length per segment, a tokens-per-second cap, no repeated 4-grams), chosen on
  the dev set by the lowest cpWER. The chosen flags are in `improve/exp/A_fix_flags.txt`.
- System B: the course maps local tag `<spkk>` to the k-th diarization speaker by arrival order in the window, so
  one missed early speaker shifts every later tag. `b_realign.py` re-maps the tags with the diarization timeline
  instead (no training).
- System B v2: Stage 2 with speaker activity from the diarization (an additive speaker-slot embedding).
- Scoring: `eval_wer_fixed.py` corrects the WER bookkeeping of the course scorer (kept as is) and also reports
  tcORC-WER.
- All settings are chosen on the dev meetings (`prepare_dev_refs.py` builds their references); the test set is
  decoded once with the chosen settings.

### 3.4 Results

AMI test meetings. cpWER and DER in %, lower is better.

| | Course baseline | Ours |
|---|---|---|
| Diarization DER (Nemotron) | 25.96 | 25.96 (unchanged) |
| System A cpWER | 33.84 | 30.18 |
| System B cpWER | 75.29 | 37.46 |

For System B, the re-mapping alone (course Stage-2 model, `b_realign.py`) gives 36.84; the 37.46 row is v2 with the
same re-mapping. Per-run scores are in `improve/exp/scores/`.

### 3.5 Project structure

```
XAI610/
├── run_baseline.sh              # course baseline, Steps 1-4, resume-safe
├── demo.sh                      # quick demo on one test meeting
├── code/
│   ├── README.md                # the course's original README
│   └── run/                     # course baseline code (unchanged)
│       ├── download_ami.sh, prepare_data.py, ami_util.py   # data
│       ├── speech_llm.py, train_speech_llm.py               # Speech LLM, Stage 1/2 training
│       ├── diarize_nemotron.py, eval_der.py                 # Step 1: diarization, DER
│       ├── transcribe_meeting.py, eval_cpwer.py             # Step 3: Systems A/B, cpWER
│       └── train_summary.py, summarize_eval.py              # Step 4: summary LoRA, ROUGE-L / BERTScore
└── improve/                     # our additions
    ├── run_diar.sh, run_dev.sh, run_v2.sh, run_test.sh, run_summ.sh, run_final.sh
    ├── transcribe_meeting.py    # improved copy of the course Step 3
    ├── pick_a_variant.py        # pick the System A variant with the lowest dev cpWER
    ├── b_realign.py             # System B tag -> speaker re-mapping with the diarization timeline
    ├── b_tag_analysis.py        # System B speaker-tag accuracy
    ├── speech_llm_act.py        # speaker-aware Speech LLM (extends the course SpeechLLM)
    ├── train_stage2_act.py      # Stage 2 with speaker activity (v2)
    ├── eval_wer_fixed.py        # corrected WER bookkeeping, tcORC-WER
    ├── tcorc_per_meeting.py     # tcORC-WER one meeting at a time
    ├── prepare_dev_refs.py      # dev-set references from the AMI annotations
    ├── summarize_chunked.py     # chunk -> summarize -> merge
    └── exp/
        ├── A_fix_flags.txt      # decoding flags chosen on dev
        └── scores/              # score files (dev and test)
```
