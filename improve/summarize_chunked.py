"""Chunk -> summarize -> merge (improvement; course summarize_eval.py untouched).

For every transcript longer than --max_transcript_tokens (7000, the course limit) the
course code keeps only the first and last 3.5k tokens. Here such a transcript is cut at
line boundaries into ceil(len / 7000) near-equal chunks, each chunk is summarised with
the same summary LoRA and prompt, and the chunk summaries are combined by
  concat : joining them, or
  merge  : one more pass of the same Qwen2.5-1.5B-Instruct with the LoRA disabled
           ("merge these partial summaries into one paragraph").
Transcripts that fit are summarised exactly as in the course code (all methods equal).
Writes all three candidates (trunc = course method, concat, merge) to --out and prints
ROUGE-L / BERTScore of each.

  python improve/summarize_chunked.py --lora checkpoints/summary_lora --ref SUMMARY_REF.jsonl \
      --out OUT.jsonl [--hyp NAME=hyp.seglst.json ...]
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import torch
from bert_score import score as bert_score
from peft import PeftModel
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "run"))
import ami_util  # noqa: E402
from train_summary import build_prompt  # noqa: E402  (course prompt, unchanged)

MERGE = ("Below are summaries of consecutive parts of one meeting. Merge them into a single "
         "one-paragraph summary of the whole meeting. Keep who proposed, decided or objected "
         "to what, and do not repeat yourself.\n\n")


def seglst_transcripts(path):
    by_meeting = defaultdict(list)
    for s in json.load(open(path)):
        by_meeting[s["session_id"]].append(dict(speaker=s["speaker"], start=s["start_time"], text=s["words"]))
    return {m: ami_util.turns_to_transcript(t) for m, t in by_meeting.items()}


def gen(model, tok, prompt, n=400):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n, do_sample=False, repetition_penalty=1.1)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def chunks(tok, transcript, max_tokens):
    lines = transcript.split("\n")
    lens = [len(tok(l + "\n", add_special_tokens=False).input_ids) for l in lines]
    n = math.ceil(sum(lens) / max_tokens)
    target = sum(lens) / n
    out, cur, cur_len = [], [], 0
    for l, k in zip(lines, lens):
        if cur and cur_len + k > target and len(out) < n - 1:
            out.append("\n".join(cur)); cur, cur_len = [], 0
        cur.append(l); cur_len += k
    out.append("\n".join(cur))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--hyp", nargs="*", default=[], help="NAME=hyp.seglst.json")
    ap.add_argument("--lora", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_transcript_tokens", type=int, default=7000)
    ap.add_argument("--no_ref_input", action="store_true", help="skip the reference-transcript input")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.llm)
    model = AutoModelForCausalLM.from_pretrained(args.llm, dtype=torch.bfloat16).cuda().eval()
    model = PeftModel.from_pretrained(model, args.lora)
    refs = [json.loads(l) for l in open(args.ref)]
    inputs = {} if args.no_ref_input else {"ref": {r["meeting"]: r["transcript"] for r in refs}}
    for h in args.hyp:
        name, path = h.split("=")
        inputs[name] = seglst_transcripts(path)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = open(args.out, "w")
    for name, trs in inputs.items():
        cand = defaultdict(list)
        golds = [r["summary"] for r in refs]
        for r in refs:
            t = trs.get(r["meeting"], "")
            trunc = gen(model, tok, build_prompt(tok, t, args.max_transcript_tokens))
            n_tok = len(tok(t, add_special_tokens=False).input_ids)
            if n_tok <= args.max_transcript_tokens:
                concat = merge = trunc
                parts = [trunc]
            else:
                parts = [gen(model, tok, build_prompt(tok, c, args.max_transcript_tokens))
                         for c in chunks(tok, t, args.max_transcript_tokens)]
                concat = " ".join(parts)
                body = "\n\n".join(f"Part {i + 1}: {p}" for i, p in enumerate(parts))
                msgs = [{"role": "user", "content": MERGE + body}]
                with model.disable_adapter():
                    merge = gen(model, tok, tok.apply_chat_template(msgs, tokenize=False,
                                                                    add_generation_prompt=True))
            for k, v in (("trunc", trunc), ("concat", concat), ("merge", merge)):
                cand[k].append(v)
            out.write(json.dumps(dict(input=name, meeting=r["meeting"], tokens=n_tok, n_chunks=len(parts),
                                      trunc=trunc, concat=concat, merge=merge)) + "\n")
            out.flush()
        for k in ("trunc", "concat", "merge"):
            rl = sum(scorer.score(g, c)["rougeL"].fmeasure for g, c in zip(golds, cand[k])) / len(refs)
            _, _, f1 = bert_score(cand[k], golds, lang="en", rescale_with_baseline=True)
            n_long = sum(len(tok(trs.get(r["meeting"], ""), add_special_tokens=False).input_ids)
                         > args.max_transcript_tokens for r in refs)
            print(f"[{name}/{k}] ROUGE-L {100 * rl:.2f}  BERTScore-F1(rescaled) {100 * f1.mean().item():.2f}  "
                  f"(n={len(refs)}, long={n_long})", flush=True)


if __name__ == "__main__":
    main()
