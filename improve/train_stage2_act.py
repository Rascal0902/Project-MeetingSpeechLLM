"""Stage 2 with speaker activity (improved copy of code/run/train_speech_llm.py --stage 2).

Same recipe as the course Stage 2 (init from checkpoints/stage1, projector + LoRA r16,
lr 2e-4, 4 epochs, cosine, effective batch 16, best dev loss kept), plus the
window's speaker activity from a diarization RTTM (see speech_llm_act.py).
Train/dev activity comes from Nemotron 3 Diarization run on the train/dev
meetings (improve/run_diar.sh), i.e. the same condition as test.

Output: the best-dev-loss checkpoint in --out_dir. The final system is v2
(--act_mode embed); --act_mode concat (default) is v1. Run from code/run/ (see run_v2.sh):

  python ../../improve/train_stage2_act.py --init ../../checkpoints/stage1 --act_mode embed --act_lr 1e-3 \
      --train data/manifests/stage2_train.jsonl --train_rttm ../../improve/exp/diar/nemotron_train \
      --dev data/manifests/stage2_dev.jsonl --dev_rttm ../../improve/exp/diar/nemotron_dev \
      --out_dir ../../checkpoints/stage2_act_v2 --batch_size 4 --grad_accum 4
"""
import argparse
import json
import math
import os
import random
import sys
import time

import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code", "run"))
sys.path.insert(0, HERE)
import ami_util  # noqa: E402
from speech_llm_act import SpeechLLMAct, window_activity  # noqa: E402


class WindowDataset(Dataset):
    """Rows {"wav","start","end","text"} + activity of the window from <rttm_dir>/<meeting>.rttm."""

    def __init__(self, path, rttm_dir, max_rows=None, root="."):
        self.rows = [json.loads(l) for l in open(path)]
        if max_rows:
            random.Random(0).shuffle(self.rows)
            self.rows = self.rows[:max_rows]
        self.root = root
        self.segs = {}
        for r in self.rows:
            m = os.path.basename(r["wav"]).split(".")[0]
            if m not in self.segs:
                self.segs[m] = ami_util.read_rttm(f"{rttm_dir}/{m}.rttm")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        path = os.path.join(self.root, r["wav"])
        sr = sf.info(path).samplerate
        wav, _ = sf.read(path, start=int(r["start"] * sr), stop=int(r["end"] * sr), dtype="float32")
        m = os.path.basename(r["wav"]).split(".")[0]
        act, _ = window_activity(self.segs[m], r["start"], r["end"])
        return wav[: 30 * sr], r["text"], act


def collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    tot, n = 0.0, 0
    for wavs, texts, acts in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += model(wavs, texts, "spk", acts).item() * len(wavs)
        n += len(wavs)
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--train_rttm", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--dev_rttm", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--init", required=True, help="Stage-1 checkpoint")
    ap.add_argument("--wav_root", default=".", help="manifest wav paths are relative to this")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--encoder", default="openai/whisper-small")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_dev", type=int, default=300)
    ap.add_argument("--no_act", action="store_true", help="ablation: same model, activity input zeroed")
    ap.add_argument("--act_mode", default="concat", choices=["concat", "embed"],
                    help="embed = v2 (final); concat = v1")
    ap.add_argument("--act_lr", type=float, default=1e-3, help="lr of the speaker-slot embedding (embed mode)")
    args = ap.parse_args()
    torch.manual_seed(0)

    model = SpeechLLMAct(args.encoder, args.llm, use_lora=False, act_mode=args.act_mode)
    model.load(args.init)                       # Stage-1 projector, widened with zero columns
    model.add_lora(args.lora_r)
    model.enable_gradient_checkpointing()
    model.train()
    params = model.trainable_parameters()
    print(f"trainable parameters: {sum(p.numel() for p in params) / 1e6:.2f} M", flush=True)

    tr = WindowDataset(args.train, args.train_rttm, root=args.wav_root)
    dv = WindowDataset(args.dev, args.dev_rttm, args.max_dev, root=args.wav_root)
    train = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=4,
                       collate_fn=collate, drop_last=True)
    dev = DataLoader(dv, batch_size=args.batch_size, num_workers=4, collate_fn=collate)
    steps = args.epochs * len(train) // args.grad_accum
    groups = [dict(params=[p for p in params if p is not getattr(model.projector, "spk_emb", None)])]
    if args.act_mode == "embed":
        with torch.no_grad():                    # e_k norm = 0.3 x mean projected-frame norm
            wavs, _, _ = collate([tr[i] for i in range(8)])
            z = torch.cat(model.audio_embeddings(wavs, None)).float()
            fn = z.norm(dim=-1).mean()
            e = model.projector.spk_emb
            e.mul_(0.3 * fn / e.norm(dim=-1, keepdim=True))
            print(f"mean frame norm {fn:.2f}; spk_emb norms {e.norm(dim=-1).tolist()}", flush=True)
        groups.append(dict(params=[model.projector.spk_emb], lr=args.act_lr, weight_decay=0.0))
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)

    step, best, t0 = 0, math.inf, time.time()
    for ep in range(args.epochs):
        for i, (wavs, texts, acts) in enumerate(train):
            if args.no_act:
                acts = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(wavs, texts, "spk", acts) / args.grad_accum
            loss.backward()
            if (i + 1) % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{steps} loss {loss.item() * args.grad_accum:.3f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / 60:.1f} min", flush=True)
        dev_loss = evaluate(model, dev)
        if args.act_mode == "embed":
            print("spk_emb norms", [round(v, 2) for v in model.projector.spk_emb.norm(dim=-1).tolist()], flush=True)
        print(f"== epoch {ep}: dev loss {dev_loss:.3f}  "
              f"max_memory_allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        if dev_loss < best:
            best = dev_loss
            model.save(args.out_dir)
            print(f"saved to {args.out_dir}", flush=True)
        # log one dev sample; eval mode, since gradient checkpointing disables the KV cache
        wav, ref, act = dev.dataset[0]
        model.eval()
        hyp = model.generate([wav], "spk", acts=[act])[0]
        model.train()
        print("ref:", ref[:200], "\nhyp:", hyp[:200], flush=True)


if __name__ == "__main__":
    main()
