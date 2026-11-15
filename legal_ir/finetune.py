"""
OPTIONAL: contrastive fine-tuning of InLegalBERT as a retriever.

InLegalBERT was pre-trained with masked-language modelling, not to put a
question close to its answer in vector space.  A short fine-tuning on the
TRAIN split (question -> its answer passage, other passages in the batch as
negatives = MultipleNegativesRanking / InfoNCE loss) usually improves dense
retrieval a lot.  Test questions are never seen during training.

Runs on CPU (slow: roughly 30-60 min per epoch on a laptop) or GPU (a few minutes).
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

from .evaluate import split_queries
from .text_utils import expand_abbreviations


def finetune(passages, model_name="law-ai/InLegalBERT", out_dir="models/inlegalbert-legalqa",
             epochs=1, batch_size=16, lr=2e-5, temperature=0.05, q_len=64, p_len=192,
             test_frac=0.2, seed=42, device="auto", max_steps=None, use_sac=True):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    from .dense import pick_device

    dev = pick_device(device)
    torch.manual_seed(seed)
    random.seed(seed)
    train, _ = split_queries(len(passages), test_frac, seed)
    pairs = [(expand_abbreviations(passages[i].question),
              passages[i].sac_text if use_sac else passages[i].text,
              passages[i].case_id) for i in train if passages[i].question]
    print(f"[finetune] {len(pairs)} training pairs | device={dev} | epochs={epochs} | batch={batch_size}")

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev)
    model.train()
    steps_per_epoch = math.ceil(len(pairs) / batch_size)
    total = steps_per_epoch * epochs if not max_steps else min(max_steps, steps_per_epoch * epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    def embed(texts, max_len):
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        out = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
        return F.normalize((out * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)

    step, t0 = 0, time.time()
    for ep in range(epochs):
        random.shuffle(pairs)
        for b in range(0, len(pairs), batch_size):
            batch = pairs[b:b + batch_size]
            if len(batch) < 2:
                continue
            qs, ps, cids = zip(*batch)
            with torch.autocast("cuda", enabled=use_amp):
                qv, pv = embed(list(qs), q_len), embed(list(ps), p_len)
                logits = qv @ pv.T / temperature
                # passages of the SAME judgment are not true negatives -> mask them out
                c = torch.tensor(cids, device=dev)
                same = (c[:, None] == c[None, :]) & ~torch.eye(len(c), dtype=torch.bool, device=dev)
                logits = logits.masked_fill(same, -1e4)
                labels = torch.arange(len(batch), device=dev)
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            opt.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()
            step += 1
            if step % 20 == 0 or step == 1:
                el = time.time() - t0
                print(f"  epoch {ep+1} step {step}/{total}  loss={loss.item():.4f}  "
                      f"elapsed={el/60:.1f} min  eta={(total-step)*el/step/60:.1f} min")
            if max_steps and step >= max_steps:
                break
        if max_steps and step >= max_steps:
            break

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"[finetune] saved fine-tuned model to {out}")
    return str(out)
