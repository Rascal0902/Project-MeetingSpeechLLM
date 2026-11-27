"""Speaker-aware Speech LLM (extends the course SpeechLLM in code/run/speech_llm.py).

The diarization's speaker activity of the 30-s window is fed to the projector:

  Whisper-small encoder (frozen) -> stack 5 -> 300 x 3,840 (10 Hz)
  speaker activity from an RTTM  ->           300 x K (K = 4, 0/1, 10 Hz)
  projector MLP -> Qwen2.5-1.5B + LoRA

Activity channel k = the k-th speaker by first appearance *inside the window*
(exactly the rule transcribe_meeting.py uses to map <spkk> back to a diarization
speaker), so the model can copy the channel index into the tag.

act_mode="embed" (v2, the final System-B model): z_t += sum_k act[t, k] * e_k, i.e. a
  learned speaker-slot embedding e_k (K x d_llm, init norm 0.3 x mean projected-frame
  norm, see train_stage2_act.py) is added to every projected frame where channel k
  is active; trained with its own higher learning rate.
act_mode="concat" (v1, not in the final system): activity is concatenated to the
  projector input (3,844 -> 2,048 -> d_llm); the extra K columns are zero-initialised,
  so the model starts as the Stage-1 projector.

Also adds the decoding option no_repeat_ngram_size to generate() (System A decoding fix).
use_act=False gives the course SpeechLLM (used for System A and course checkpoints).
Library module, used by train_stage2_act.py and transcribe_meeting.py.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "run"))
from speech_llm import INSTRUCTIONS, SpeechLLM  # noqa: E402  (course code, unchanged)

K_SPK = 4          # AMI meetings have 4 speakers (more are dropped; rare)
ACT_HZ = 10        # projector frame rate (50 Hz / stack 5)
N_FRAMES = 300     # 30 s


def window_activity(segs, ws, we, k_spk=K_SPK, hz=ACT_HZ, n=N_FRAMES):
    """segs: [(start, end, spk)] of one meeting (RTTM). Returns (n x k) float32
    activity for the window [ws, we) and the local speaker order (same rule as
    system_b in transcribe_meeting.py)."""
    inside = sorted((max(s, ws), spk) for s, e, spk in segs if s < we and e > ws)
    order = list(dict.fromkeys(spk for _, spk in inside))
    act = np.zeros((n, k_spk), dtype=np.float32)
    for s, e, spk in segs:
        if s < we and e > ws:
            k = order.index(spk)
            if k < k_spk:
                a = int(math.floor((max(s, ws) - ws) * hz))
                b = int(math.ceil((min(e, we) - ws) * hz))
                act[max(a, 0): min(b, n), k] = 1.0
    return act, order


class SpeechLLMAct(SpeechLLM):
    def __init__(self, *args, use_act=True, k_spk=K_SPK, act_mode="concat", **kw):
        super().__init__(*args, **kw)
        self.use_act = use_act
        self.k_spk = k_spk
        self.act_mode = act_mode
        if use_act and act_mode == "embed":
            d = self.projector.net[-1].out_features
            self.projector.spk_emb = nn.Parameter(torch.randn(k_spk, d, device=self.device) / math.sqrt(d))
        elif use_act:                     # widen first projector layer by K columns
            lin = self.projector.net[0]
            new = nn.Linear(lin.in_features + k_spk, lin.out_features).to(lin.weight.device)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, : lin.in_features] = lin.weight
                new.bias.copy_(lin.bias)
            self.projector.net[0] = new

    # -------------------------------------------------------------- checkpoints
    def load(self, ckpt_dir, lora_trainable=False):
        """Loads a Stage-1/Stage-2 checkpoint; a 3,840-input projector (no
        activity) is widened with zero columns."""
        sd = torch.load(f"{ckpt_dir}/projector.pt", map_location=self.device)
        w = sd["net.0.weight"]
        cur = self.projector.net[0].weight
        if hasattr(self.projector, "spk_emb") and "spk_emb" not in sd:
            sd["spk_emb"] = self.projector.spk_emb.data          # Stage-1 ckpt: keep the init
        if w.shape[1] != cur.shape[1]:
            pad = torch.zeros(w.shape[0], cur.shape[1] - w.shape[1], dtype=w.dtype, device=w.device)
            sd["net.0.weight"] = torch.cat([w, pad], 1)
        self.projector.load_state_dict(sd)
        if os.path.isdir(f"{ckpt_dir}/lora"):
            from peft import PeftModel
            self.llm = PeftModel.from_pretrained(self.llm, f"{ckpt_dir}/lora",
                                                 is_trainable=lora_trainable)

    # -------------------------------------------------------------------- audio
    def audio_embeddings(self, wavs, acts=None):
        h, n_frames = self.encode(wavs)
        p, s = self.projector, self.projector.stack
        b, t, d = h.shape
        t = t // s * s
        x = h[:, :t].reshape(b, t // s, d * s)
        a = None
        if self.use_act:
            a = torch.zeros(b, x.shape[1], self.k_spk, device=x.device, dtype=x.dtype)
            if acts is not None:
                for i, act in enumerate(acts):
                    m = min(len(act), x.shape[1])
                    a[i, :m] = torch.as_tensor(act[:m], device=x.device, dtype=x.dtype)
            if self.act_mode == "concat":
                x = torch.cat([x, a], -1)
        z = p.net(x)
        if self.use_act and self.act_mode == "embed":
            z = z + a.to(z.dtype) @ p.spk_emb.to(z.dtype)
        z = z.to(torch.bfloat16)
        return [z[i, : max(1, math.ceil(n / s))] for i, n in enumerate(n_frames)]

    # ------------------------------------------------------------------ forward
    def forward(self, wavs, texts, task="spk", acts=None):
        audio = self.audio_embeddings(wavs, acts)
        pre, post = self._prompt_parts(INSTRUCTIONS[task])
        seqs, labels = [], []
        for a, text in zip(audio, texts):
            tgt = self._ids(text + "<|im_end|>")
            emb = torch.cat([self._embed(pre), a, self._embed(post), self._embed(tgt)])
            lab = torch.full((emb.shape[0],), -100, device=self.device)
            lab[-len(tgt):] = tgt
            seqs.append(emb)
            labels.append(lab)
        L = max(e.shape[0] for e in seqs)
        d = seqs[0].shape[1]
        x = torch.zeros(len(seqs), L, d, dtype=torch.bfloat16, device=self.device)
        y = torch.full((len(seqs), L), -100, device=self.device)
        mask = torch.zeros(len(seqs), L, dtype=torch.long, device=self.device)
        for i, (e, l) in enumerate(zip(seqs, labels)):
            x[i, : len(e)], y[i, : len(l)], mask[i, : len(e)] = e, l, 1
        return self.llm(inputs_embeds=x, attention_mask=mask, labels=y).loss

    @torch.no_grad()
    def generate(self, wavs, task="spk", max_new_tokens=256, num_beams=1, acts=None,
                 repetition_penalty=1.1, no_repeat_ngram_size=0):
        audio = self.audio_embeddings(wavs, acts)
        pre, post = self._prompt_parts(INSTRUCTIONS[task])
        seqs = [torch.cat([self._embed(pre), a, self._embed(post)]) for a in audio]
        L, d = max(e.shape[0] for e in seqs), seqs[0].shape[1]
        x = torch.zeros(len(seqs), L, d, dtype=torch.bfloat16, device=self.device)
        mask = torch.zeros(len(seqs), L, dtype=torch.long, device=self.device)
        for i, e in enumerate(seqs):
            x[i, L - len(e):], mask[i, L - len(e):] = e, 1
        kw = dict(no_repeat_ngram_size=no_repeat_ngram_size) if no_repeat_ngram_size else {}
        out = self.llm.generate(inputs_embeds=x, attention_mask=mask,
                                max_new_tokens=max_new_tokens, num_beams=num_beams,
                                do_sample=False, repetition_penalty=repetition_penalty,
                                pad_token_id=self.tokenizer.pad_token_id, **kw)
        return [t.strip() for t in self.tokenizer.batch_decode(out, skip_special_tokens=True)]
