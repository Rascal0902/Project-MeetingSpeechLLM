"""Pick the variant with the lowest dev cpWER and print its flags (stdout);
per-variant cpWER goes to stderr. Used by run_dev.sh and run_v2.sh.

  python improve/pick_a_variant.py DEV_REF.seglst.json HYP1.seglst.json::FLAGS1 HYP2.seglst.json::FLAGS2 ...
"""
import json, sys, os
import meeteval
from meeteval.wer import combine_error_rates
from meeteval.wer.api import cpwer
ref = meeteval.io.SegLST(json.load(open(sys.argv[1])))
best = None
for item in sys.argv[2:]:
    path, flags = item.split("::")
    r = 100 * combine_error_rates(*cpwer(ref, meeteval.io.SegLST(json.load(open(path)))).values()).error_rate
    print(f"# dev cpWER {r:.2f}  {os.path.basename(path)}", file=sys.stderr)
    if best is None or r < best[0]:
        best = (r, flags)
print(best[1])
