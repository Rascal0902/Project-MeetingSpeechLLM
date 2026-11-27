"""System B speaker-tag analysis: local tag accuracy on correctly recognised words,
tag confusion, tag-switch counts and example windows (optional --json_out).

Per 30-s window (same windows as transcribe_meeting.py system_b):
  ref : words whose midpoint is in the window, tagged by order of first
        appearance (= the Stage-2 training target, ami_util.serialize_with_tags)
  hyp : B segments of the window in output order; the local tag is recovered as
        1 + index of the mapped speaker in the window's RTTM arrival order
        (tags above the number of RTTM speakers were clipped by the mapping)
Words are aligned with Levenshtein; only identical aligned words are scored.

  python improve/b_tag_analysis.py --hyp code/run/exp/hyp/B.seglst.json --rttm_dir code/run/exp/diar/nemotron
"""
import argparse
import collections
import itertools
import json
import os
import sys

import numpy as np
import soundfile as sf

R = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(R, "..", "code", "run")
sys.path.insert(0, RUN)
import ami_util  # noqa: E402


def align(a, b):
    """Levenshtein alignment; returns list of (i, j) with a[i] == b[j] on the best path."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1); d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ai != b[j - 1]))
    i, j, out = n, m, []
    while i > 0 and j > 0:
        if d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] == b[j - 1]:
                out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--rttm_dir", required=True)
    ap.add_argument("--meetings", default=os.path.join(RUN, "data", "test.meetings.txt"))
    ap.add_argument("--wav_dir", default=os.path.join(RUN, "data", "wav"))
    ap.add_argument("--ann_dir", default=os.path.join(RUN, "data", "ami_annotations"))
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--json_out", default=None)
    a = ap.parse_args()

    hyp = collections.defaultdict(list)
    for s in json.load(open(a.hyp)):
        hyp[s["session_id"]].append(s)
    conf = np.zeros((5, 5), dtype=np.int64)        # ref tag 1..4(+), hyp tag 1..4(+)
    n_ok = n_match = n_perm = 0
    sw_ref = sw_hyp = 0
    ntag_ref, ntag_hyp = [], []
    per_win = []
    for m in open(a.meetings).read().split():
        words = ami_util.read_words(a.ann_dir, m)
        segs = ami_util.read_rttm(f"{a.rttm_dir}/{m}.rttm")
        dur = sf.info(os.path.join(a.wav_dir, f"{m}.Mix-Headset.wav")).duration
        hs = sorted(hyp[m], key=lambda s: s["start_time"])
        for ws in range(0, int(dur) + 1, 30):
            if ws >= dur - 0.5:
                continue
            we = min(ws + 30.0, dur)
            rw = [x for x in words if ws <= (x[0] + x[1]) / 2 < we]
            order_ref = list(dict.fromkeys(x[2] for x in rw))
            ref = [(x[3], order_ref.index(x[2]) + 1) for x in rw]
            inside = sorted((max(s, ws), spk) for s, e, spk in segs if s < we and e > ws)
            order = list(dict.fromkeys(spk for _, spk in inside))
            hw = []
            for s in hs:
                if ws <= s["start_time"] < ws + 1.0:
                    k = order.index(s["speaker"]) + 1 if s["speaker"] in order else 0
                    hw += [(w, k) for w in s["words"].split()]
            pairs = align([w for w, _ in ref], [w for w, _ in hw])
            ok = sum(ref[i][1] == hw[j][1] for i, j in pairs)
            # best per-window relabelling of hyp tags (how much is only a numbering shift)
            cnt = collections.Counter((ref[i][1], hw[j][1]) for i, j in pairs)
            rt = sorted({r for r, _ in cnt}); ht = sorted({h for _, h in cnt})
            best = 0
            if rt and ht:
                small, big = (ht, rt) if len(ht) <= len(rt) else (rt, ht)
                for perm in itertools.permutations(big, len(small)):
                    mp = dict(zip(small, perm))
                    v = sum(c for (r, h), c in cnt.items()
                            if (mp.get(h) == r if small is ht else mp.get(r) == h))
                    best = max(best, v)
            n_perm += best
            for i, j in pairs:
                conf[min(ref[i][1], 5) - 1, min(max(hw[j][1], 1), 5) - 1] += 1
            n_ok += ok; n_match += len(pairs)
            sw_ref += sum(ref[i][1] != ref[i - 1][1] for i in range(1, len(ref)))
            sw_hyp += sum(hw[j][1] != hw[j - 1][1] for j in range(1, len(hw)))
            ntag_ref.append(len({t for _, t in ref})); ntag_hyp.append(len({t for _, t in hw}))
            per_win.append(dict(meeting=m, start=ws, n=len(pairs), acc=ok / max(len(pairs), 1),
                                ref=" ".join(f"<{t}>{w}" if i == 0 or ref[i - 1][1] != t else w
                                             for i, (w, t) in enumerate(ref)),
                                hyp=" ".join(f"<{t}>{w}" if j == 0 or hw[j - 1][1] != t else w
                                             for j, (w, t) in enumerate(hw))))
    acc = 100 * n_ok / max(n_match, 1)
    rs = conf.sum(1)
    print(f"{os.path.basename(a.hyp)}: windows {len(per_win)}  matched words {n_match}  "
          f"local tag accuracy {acc:.1f}%  | with best per-window relabelling {100 * n_perm / max(n_match, 1):.1f}%")
    print(f"tag switches: ref {sw_ref}  hyp {sw_hyp}  | mean #tags/window ref {np.mean(ntag_ref):.2f} "
          f"hyp {np.mean(ntag_hyp):.2f}")
    print(f"spk1 share: ref {rs[0] / rs.sum():.2f}  hyp {conf.sum(0)[0] / conf.sum():.2f}  | "
          f"ref-spk1 words tagged 2-4: {100 * (1 - conf[0, 0] / max(rs[0], 1)):.1f}%")
    print("confusion (rows ref spk1..4,5+; cols hyp spk1..4,5+; row-normalised %):")
    for i in range(5):
        print(f"  ref{i + 1}: " + " ".join(f"{100 * conf[i, j] / max(rs[i], 1):5.1f}" for j in range(5))
              + f"   (n={rs[i]})")
    good = [w for w in per_win if w["n"] >= 40]
    for w in sorted(good, key=lambda w: w["acc"])[: a.examples]:
        print(f"-- example {w['meeting']} {w['start']}s (tag acc {100 * w['acc']:.0f}%)\n   REF: {w['ref'][:300]}\n   HYP: {w['hyp'][:300]}")
    if a.json_out:
        json.dump(dict(acc=acc, perm_acc=100 * n_perm / max(n_match, 1), matched=n_match, conf=conf.tolist(), sw_ref=sw_ref, sw_hyp=sw_hyp),
                  open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
