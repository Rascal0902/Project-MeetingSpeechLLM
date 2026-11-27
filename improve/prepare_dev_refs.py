"""Dev-set references from the AMI annotations (same recipe as prepare_data.py for test).

Outputs: improve/data/dev_ref.seglst.json, improve/data/dev_summary_ref.jsonl
  python improve/prepare_dev_refs.py
"""
import json, os, sys
R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(R, "..", "code", "run"))
import ami_util
ANN = os.path.join(R, "..", "code", "run", "data", "ami_annotations")
meetings = open(os.path.join(R, "..", "code", "run", "data", "dev.meetings.txt")).read().split()
seglst, summ = [], []
for m in meetings:
    turns = ami_util.words_to_turns(ami_util.read_words(ANN, m))
    seglst += ami_util.to_seglst(m, turns)
    s = ami_util.read_summary(ANN, m)
    if s:
        summ.append(dict(meeting=m, transcript=ami_util.turns_to_transcript(turns), summary=s))
ami_util.write_json(seglst, f"{R}/data/dev_ref.seglst.json")
with open(f"{R}/data/dev_summary_ref.jsonl", "w") as f:
    for r in summ:
        f.write(json.dumps(r) + "\n")
print(len(meetings), "dev meetings,", len(seglst), "ref turns,", len(summ), "with summary")
