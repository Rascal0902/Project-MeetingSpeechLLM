"""tcORC-WER (collar 5 s) one meeting at a time, each in its own process with a memory cap
(the all-meetings call can exceed RAM). Prints per-meeting results and the total.

  python improve/tcorc_per_meeting.py --ref REF --hyp HYP --json_out OUT [--mem_gb 12 --timeout 1800]
"""
import argparse, json, os, resource, subprocess, sys

R = os.path.dirname(os.path.abspath(__file__))


def one(ref_path, hyp_path, m):
    import meeteval
    from meeteval.wer.api import tcorcwer
    ref = [s for s in json.load(open(ref_path)) if s["session_id"] == m]
    hyp = [s for s in json.load(open(hyp_path)) if s["session_id"] == m]
    e = tcorcwer(meeteval.io.SegLST(ref), meeteval.io.SegLST(hyp), collar=5)[m]
    print(json.dumps(dict(errors=e.errors, length=e.length)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--hyp", required=True)
    ap.add_argument("--json_out"); ap.add_argument("--one")
    ap.add_argument("--mem_gb", type=float, default=12); ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    if a.one:
        return one(a.ref, a.hyp, a.one)
    cap = int(a.mem_gb * 2 ** 30)
    lim = lambda: resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    res = {}
    for m in sorted({s["session_id"] for s in json.load(open(a.ref))}):
        try:
            p = subprocess.run([sys.executable, __file__, "--ref", a.ref, "--hyp", a.hyp, "--one", m],
                               capture_output=True, text=True, timeout=a.timeout, preexec_fn=lim)
            res[m] = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else f"failed rc={p.returncode}"
        except subprocess.TimeoutExpired:
            res[m] = "timeout"
        print(m, res[m], flush=True)
    ok = [v for v in res.values() if isinstance(v, dict)]
    err, n = sum(v["errors"] for v in ok), sum(v["length"] for v in ok)
    res["_total"] = dict(meetings_ok=len(ok), meetings=len(res), tcORC=100 * err / max(n, 1), errors=err, length=n)
    print("TOTAL", res["_total"], flush=True)
    if a.json_out:
        json.dump(res, open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
