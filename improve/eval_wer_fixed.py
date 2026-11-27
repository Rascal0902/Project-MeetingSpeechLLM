"""Corrected WER bookkeeping for Step 3 (the course eval_cpwer.py is kept as-is).

Prints for every hypothesis:
  cpWER        : MeetEval cpWER (identical to the course script)
  WER_course   : course "speaker-agnostic" WER = all segments relabelled to one
                 speaker and concatenated by segment start (eval_cpwer.py)
  tcORC-WER    : MeetEval time-constrained ORC-WER, collar 5 s (speaker-agnostic:
                 each reference utterance may go to any hypothesis stream; word
                 order only inside segments + a loose time constraint)
  WER_fixed    : A -> tcORC-WER (A segments overlap/are long, so time-order
                 concatenation scrambles word order: a perfect A hypothesis gets
                 WER_course ~20 %); B -> WER_course (B segments are already in
                 serialized order; perfect B hypothesis floor ~0.1 %, while
                 tcORC is meaningless for B because B has no word times)
  attribution  : cpWER - WER_fixed

  python improve/eval_wer_fixed.py --ref REF.seglst.json --hyp A=... B=... [--json_out res.json]
  python improve/eval_wer_fixed.py --floor --ref ... --rttm_dir data/ref_rttm   # perfect-hypothesis test

The system (A or B) is taken from the first letter of each NAME in --hyp NAME=path;
--json_out stores all scores.
"""
import argparse
import copy
import importlib.util
import json
import os
import sys

import meeteval
from meeteval.wer import combine_error_rates
from meeteval.wer.api import cpwer, tcorcwer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code", "run"))
import ami_util  # noqa: E402


def _rate(per_session):
    return 100 * combine_error_rates(*per_session.values()).error_rate


def single(segs):
    segs = copy.deepcopy(segs)
    for s in segs:
        s["speaker"] = "all"
    return segs


def score(ref, hyp, system, b_tcorc=False):
    ref_l = meeteval.io.SegLST(ref)
    hyp_l = meeteval.io.SegLST(hyp)
    cpr = combine_error_rates(*cpwer(ref_l, hyp_l).values())
    cp = 100 * cpr.error_rate
    n_hyp = sum(len(x["words"].split()) for x in hyp)
    wc = _rate(cpwer(meeteval.io.SegLST(single(ref)), meeteval.io.SegLST(single(hyp))))
    # tcORC for B is off by default: B has no word times (meaningless score) and it is very slow.
    tc = _rate(tcorcwer(ref_l, hyp_l, collar=5)) if system == "A" or b_tcorc else float("nan")
    fixed = tc if system == "A" else wc
    return dict(cpWER=cp, WER_course=wc, tcORC=tc, WER_fixed=fixed, attribution=cp - fixed,
                ins=cpr.insertions, dels=cpr.deletions, subs=cpr.substitutions, ref_words=cpr.length,
                hyp_words=n_hyp)


def fmt(name, r):
    return (f"{name}: cpWER {r['cpWER']:.2f}%  WER_course {r['WER_course']:.2f}%  "
            f"tcORC-WER(c5) {r['tcORC']:.2f}%  WER_fixed {r['WER_fixed']:.2f}%  "
            f"attribution {r['attribution']:+.2f}%p  | cp ins/del/sub {r['ins']}/{r['dels']}/{r['subs']} "
            f"hyp/ref words {r['hyp_words']}/{r['ref_words']}")


def perfect_hyps(ref, rttm_dir, ann_dir):
    """Perfect transcripts cut like A-oracle (merged RTTM segments) and like B (30-s windows)."""
    spec = importlib.util.spec_from_file_location(
        "course_tm", os.path.join(HERE, "..", "code", "run", "transcribe_meeting.py"))
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    hyp_a, hyp_b = [], []
    for m in sorted({s["session_id"] for s in ref}):
        words = ami_util.read_words(ann_dir, m)
        # RTTM speaker ids differ from AMI speaker letters: map them by maximum time overlap
        segs = ami_util.read_rttm(f"{rttm_dir}/{m}.rttm")
        pieces = tm.merge_segments(segs)
        ov = {}
        for s, e, spk, w in words:
            for ps, pe, pspk in segs:
                if ps < e and pe > s:
                    ov[(spk, pspk)] = ov.get((spk, pspk), 0) + min(e, pe) - max(s, ps)
        best = {}
        for (a, b), v in sorted(ov.items(), key=lambda x: -x[1]):
            if a not in best and b not in best.values():
                best[a] = b
        buckets = {i: [] for i in range(len(pieces))}
        for s, e, spk, w in words:
            mid, rs = (s + e) / 2, best.get(spk)
            cand = [i for i, (ps, pe, pspk) in enumerate(pieces) if pspk == rs] or list(range(len(pieces)))
            i = min(cand, key=lambda i: 0 if pieces[i][0] <= mid < pieces[i][1]
                    else min(abs(mid - pieces[i][0]), abs(mid - pieces[i][1])))
            buckets[i].append(w)
        for i, (ps, pe, pspk) in enumerate(pieces):
            if buckets[i]:
                hyp_a.append(dict(session_id=m, speaker=pspk, start_time=ps, end_time=pe, words=" ".join(buckets[i])))
        dur = max(e for _, e, _, _ in words) + 1
        for w0 in ami_util.make_windows(words, dur):
            ws = [x for x in words if w0["start"] <= (x[0] + x[1]) / 2 < w0["end"]]
            turns, prev = [], None
            for s, e, spk, w in ws:
                if spk != prev:
                    turns.append([spk, []]); prev = spk
                turns[-1][1].append(w)
            for j, (spk, wl) in enumerate(turns):
                hyp_b.append(dict(session_id=m, speaker=spk, start_time=w0["start"] + j * 1e-3,
                                  end_time=w0["end"], words=" ".join(wl)))
    return hyp_a, hyp_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--hyp", nargs="*", default=[], help="NAME=path; NAME starting with A or B selects the system")
    ap.add_argument("--floor", action="store_true", help="also score perfect hypotheses (needs --rttm_dir)")
    ap.add_argument("--rttm_dir", default=None, help="--floor: RTTMs that cut the perfect A hypothesis")
    ap.add_argument("--ann_dir", default=os.path.join(HERE, "..", "code", "run", "data", "ami_annotations"))
    ap.add_argument("--json_out", default=None)
    ap.add_argument("--b_tcorc", action="store_true", help="also compute tcORC for B (slow, not meaningful)")
    args = ap.parse_args()
    ref = json.load(open(args.ref))
    res = {}
    if args.floor:
        ha, hb = perfect_hyps(ref, args.rttm_dir, args.ann_dir)
        for name, h, sysn in (("perfect_A_oracle_cut", ha, "A"), ("perfect_B_window_cut", hb, "B")):
            res[name] = score(ref, h, sysn, args.b_tcorc)
            print(fmt(name, res[name]), flush=True)
    for item in args.hyp:
        name, path = item.split("=", 1)
        res[name] = score(ref, json.load(open(path)), name.lstrip("_")[0].upper(), args.b_tcorc)
        print(fmt(name, res[name]), flush=True)
    if args.json_out:
        json.dump(res, open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
