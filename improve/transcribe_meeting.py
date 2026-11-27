"""Step 3 (improved copy of code/run/transcribe_meeting.py; the course file is untouched).

Changes (all off by default -> same behaviour as the course script):
  System A decoding fix
    --max_len 20         merge/split segments to <= 20 s (Stage 1 was trained on 1-20 s);
                         long segments are split into equal pieces
    --tok_per_sec 6      max_new_tokens = 6 * (longest segment in batch, s) + 16
                         (covers 100 % of Stage-1 dev segments; stops repetition loops)
    --no_repeat_ngram 4  forbid any repeated 4-gram while decoding
    Segments are batched in duration order so the per-batch token cap is tight.
  System B speaker activity
    --act                Stage-2 model trained with speaker activity (improve/speech_llm_act.py);
                         the activity comes from the same --rttm_dir used for tag mapping
    --act_mode embed     v2 checkpoint (final); the default "concat" is v1
    --raw_out f.jsonl    also store the raw tagged output of every window
                         (input --raw of improve/b_realign.py)

Output: --out seglst (+ --raw_out for B). Run from code/run/ (default --wav_dir / --meetings
are relative to it), e.g. final A on test:
  python ../../improve/transcribe_meeting.py --system A --ckpt ../../checkpoints/stage1 --rttm_dir exp/diar/nemotron \
      --out ../../improve/exp/hyp/test/A_fix.seglst.json --max_len 20 --tok_per_sec 6 --no_repeat_ngram 4
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code", "run"))
sys.path.insert(0, HERE)
import ami_util  # noqa: E402
from speech_llm_act import SpeechLLMAct, window_activity  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "course_tm", os.path.join(HERE, "..", "code", "run", "transcribe_meeting.py"))
_course = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_course)
batched, parse_tagged = _course.batched, _course.parse_tagged   # course helpers, unchanged

SR = 16000


def merge_segments(segs, max_gap=0.5, max_len=29.0, min_len=0.3, even=False):
    """Course merge_segments + optional equal-length split of long segments."""
    out = []
    for s, e, spk in sorted(segs):
        if out and out[-1][2] == spk and s - out[-1][1] <= max_gap and e - out[-1][0] <= max_len:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e, spk])
    pieces = []
    for s, e, spk in out:
        if even and e - s > max_len:
            n = math.ceil((e - s) / max_len)
            step = (e - s) / n
            pieces += [(s + i * step, s + (i + 1) * step, spk) for i in range(n)]
            continue
        while e - s > max_len:
            pieces.append((s, s + max_len, spk))
            s += max_len
        if e - s >= min_len:
            pieces.append((s, e, spk))
    return pieces


def system_a(model, meeting, audio, segs, args):
    segs_m = merge_segments(segs, max_len=args.max_len, even=args.max_len < 29.0)
    if args.tok_per_sec > 0:                       # duration-sorted batches, tight token cap
        segs_m = sorted(segs_m, key=lambda x: x[1] - x[0])
    turns = []
    for batch in batched(segs_m, args.batch_size):
        wavs = [audio[int(s * SR): int(e * SR)] for s, e, _ in batch]
        mnt = 256
        if args.tok_per_sec > 0:
            mnt = min(256, int(args.tok_per_sec * max(e - s for s, e, _ in batch)) + 16)
        hyps = model.generate(wavs, task="asr", max_new_tokens=mnt,
                              no_repeat_ngram_size=args.no_repeat_ngram)
        for (s, e, spk), hyp in zip(batch, hyps):
            hyp = ami_util.normalize(hyp)
            if hyp:
                turns.append(dict(speaker=spk, start=s, end=e, text=hyp))
    return sorted(turns, key=lambda t: t["start"]), []


def system_b(model, meeting, audio, segs, args, win=30.0):
    dur = len(audio) / SR
    windows = [(t, min(t + win, dur)) for t in range(0, int(dur) + 1, int(win)) if t < dur - 0.5]
    talk = {}
    for s, e, spk in segs:
        talk[spk] = talk.get(spk, 0.0) + e - s
    fallback = max(talk, key=talk.get) if talk else "unknown"
    turns, raw = [], []
    for batch in batched(windows, args.batch_size):
        wavs = [audio[int(s * SR): int(e * SR)] for s, e in batch]
        acts = [window_activity(segs, ws, we)[0] for ws, we in batch] if args.act else None
        hyps = model.generate(wavs, task="spk", max_new_tokens=320, acts=acts)
        for (ws, we), hyp in zip(batch, hyps):
            inside = sorted((max(s, ws), spk) for s, e, spk in segs if s < we and e > ws)
            order = list(dict.fromkeys(spk for _, spk in inside))
            raw.append(dict(meeting=meeting, start=ws, end=we, order=order, hyp=hyp))
            for j, (k, words) in enumerate(parse_tagged(hyp)):
                spk = order[min(k, len(order)) - 1] if order else fallback
                turns.append(dict(speaker=spk, start=ws + j * 1e-3, end=we, text=words))
    return turns, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["A", "B"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rttm_dir", required=True)
    ap.add_argument("--wav_dir", default="data/wav")
    ap.add_argument("--meetings", default="data/test.meetings.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--encoder", default="openai/whisper-small")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=float, default=29.0, help="A: max segment length in s (29 = course)")
    ap.add_argument("--tok_per_sec", type=float, default=0, help="A: token cap per s of audio (0 = off)")
    ap.add_argument("--no_repeat_ngram", type=int, default=0, help="A: forbid repeated n-grams (0 = off)")
    ap.add_argument("--act", action="store_true", help="B: checkpoint with speaker-activity input")
    ap.add_argument("--act_mode", default="concat", choices=["concat", "embed"],
                    help="B with --act: embed = v2 (final), concat = v1")
    ap.add_argument("--raw_out", default=None, help="B: write raw tagged window outputs (jsonl)")
    args = ap.parse_args()

    model = SpeechLLMAct(args.encoder, args.llm, use_act=args.act, act_mode=args.act_mode)
    model.load(args.ckpt)
    model.eval()

    seglst, raws = [], []
    for m in open(args.meetings).read().split():
        audio, sr = sf.read(os.path.join(args.wav_dir, f"{m}.Mix-Headset.wav"), dtype="float32")
        assert sr == SR
        segs = ami_util.read_rttm(f"{args.rttm_dir}/{m}.rttm")
        run = system_a if args.system == "A" else system_b
        turns, raw = run(model, m, audio, segs, args)
        seglst += ami_util.to_seglst(m, turns)
        raws += raw
        print(f"{m}: {len(turns)} turns", flush=True)
    ami_util.write_json(seglst, args.out)
    if args.raw_out:
        with open(args.raw_out, "w") as f:
            for r in raws:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
