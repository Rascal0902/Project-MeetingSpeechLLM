"""System B tag -> speaker re-mapping with the diarization timeline (CPU, no training).

The course mapping sends local tag <spkk> to the k-th diarization speaker by arrival order
in the 30-s window, so one missed early speaker shifts every later tag. Here the hypothesis
words of a window are spread over the window's speech-active time (union of RTTM segments)
in output order, assuming a uniform speaking rate; every word votes for the speakers active
at its estimated time.
  --mode tag  : one-to-one tag -> speaker assignment maximising the votes (Hungarian);
                tags without votes keep the course mapping
  --mode turn : every hypothesis turn goes to its most-voted speaker
  --mode hybrid --lam L : turn mode with a bonus L (vote share in [0, 1]) for the
                course-mapped speaker; L = 0 is turn mode

Input: B seglst (+ optional raw tagged outputs from transcribe_meeting.py --raw_out) and RTTMs.
Output: re-mapped seglst.
  python improve/b_realign.py --hyp B.seglst.json --rttm_dir RTTM --out OUT.seglst.json \
      [--raw B.raw.jsonl] [--mode hybrid --lam 0.2]
"""
import argparse
import collections
import importlib.util
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code", "run"))
import ami_util  # noqa: E402


def active_union(segs, ws, we):
    iv = sorted((max(s, ws), min(e, we)) for s, e, _ in segs if s < we and e > ws)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def word_times(n, union):
    """Times of n words spread uniformly over the speech-active intervals."""
    lens = np.array([e - s for s, e in union])
    cum = np.concatenate([[0], np.cumsum(lens)])
    pos = (np.arange(n) + 0.5) / n * cum[-1]
    idx = np.clip(np.searchsorted(cum, pos, side="right") - 1, 0, len(union) - 1)
    return [union[i][0] + p - cum[i] for i, p in zip(idx, pos)]


def realign_window(turns, segs, ws, we, mode, lam=0.0):
    """turns: [(tag, mapped_spk, words)] in output order -> list of new speakers.
    lam: hybrid-mode bonus for the course-mapped speaker."""
    segs = [x for x in segs if x[0] < we and x[1] > ws]
    union = active_union(segs, ws, we)
    words = [(j, w) for j, (_, _, ws_) in enumerate(turns) for w in ws_.split()]
    if not union or not words:
        return [spk for _, spk, _ in turns]
    times = word_times(len(words), union)
    spks = sorted({spk for s, e, spk in segs if s < we and e > ws})
    votes_turn = np.zeros((len(turns), len(spks)))
    for (j, _), t in zip(words, times):
        act = [i for i, sp in enumerate(spks) if any(s <= t < e for s, e, x in segs if x == sp)]
        for i in act:
            votes_turn[j, i] += 1.0 / len(act)
    if mode == "hybrid":                         # timing votes + prior on the model's own tag mapping
        out = []
        for v, (_, spk, _) in zip(votes_turn, turns):
            if v.sum() == 0:
                out.append(spk); continue
            sc = v / v.sum() + lam * np.array([sp == spk for sp in spks], dtype=float)
            out.append(spks[int(sc.argmax())])
        return out
    if mode == "turn":
        return [spks[int(v.argmax())] if v.sum() > 0 else spk for v, (_, spk, _) in zip(votes_turn, turns)]
    tags = sorted({tag for tag, _, _ in turns})
    vt = np.zeros((len(tags), len(spks)))
    for j, (tag, _, _) in enumerate(turns):
        vt[tags.index(tag)] += votes_turn[j]
    rows, cols = linear_sum_assignment(-vt)
    assign = {tags[r]: spks[c] for r, c in zip(rows, cols) if vt[r, c] > 0}
    for r, tag in enumerate(tags):               # more tags than speakers: best speaker
        if tag not in assign and vt[r].sum() > 0:
            assign[tag] = spks[int(vt[r].argmax())]
    return [assign.get(tag, spk) for tag, spk, _ in turns]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--rttm_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default=None, help="raw tagged outputs (exact tags); else tags are inverted")
    ap.add_argument("--mode", default="tag", choices=["tag", "turn", "hybrid"])
    ap.add_argument("--lam", type=float, default=0.0, help="hybrid mode: bonus for the course-mapped speaker")
    args = ap.parse_args()

    raw = {}
    if args.raw:                                 # course tag parser (code/run/transcribe_meeting.py)
        spec = importlib.util.spec_from_file_location(
            "course_tm", os.path.join(HERE, "..", "code", "run", "transcribe_meeting.py"))
        tm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tm)
        for l in open(args.raw):
            r = json.loads(l)
            raw[(r["meeting"], int(r["start"]))] = [k for k, _ in tm.parse_tagged(r["hyp"])]
    wins = collections.defaultdict(list)
    for s in json.load(open(args.hyp)):
        wins[(s["session_id"], int(s["start_time"] + 1e-6))].append(s)
    rttm, out, changed, total = {}, [], 0, 0
    for (m, ws), segs_h in sorted(wins.items()):
        if m not in rttm:
            rttm[m] = ami_util.read_rttm(f"{args.rttm_dir}/{m}.rttm")
        segs = rttm[m]
        segs_h = sorted(segs_h, key=lambda s: s["start_time"])
        we = segs_h[0]["end_time"]
        inside = sorted((max(s, ws), spk) for s, e, spk in segs if s < we and e > ws)
        order = list(dict.fromkeys(spk for _, spk in inside))
        tags = raw.get((m, ws))
        if tags is None or len(tags) != len(segs_h):
            tags = [order.index(s["speaker"]) + 1 if s["speaker"] in order else 99 for s in segs_h]
        new = realign_window([(t, s["speaker"], s["words"]) for t, s in zip(tags, segs_h)],
                             segs, ws, we, args.mode, args.lam)
        for s, sp in zip(segs_h, new):
            n = len(s["words"].split())
            total += n
            changed += n * (sp != s["speaker"])
            out.append(dict(s, speaker=sp))
    ami_util.write_json(out, args.out)
    print(f"{os.path.basename(args.hyp)} -> {args.out}: {len(wins)} windows, "
          f"words re-assigned {100 * changed / max(total, 1):.1f}%")


if __name__ == "__main__":
    main()
