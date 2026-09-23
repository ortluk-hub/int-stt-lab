#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, '.')

import argparse
import torch
import numpy as np
from src.data.asr_dataset import ASRDataset
from tokenizers import Tokenizer
import json
from src.model_wide.int_ctc_encoder_wide import IntCTCEncoder
from src.model.int_layers import float_to_int8
import time

print("Script started", flush=True)

# Mock args
class Args:
    train_manifest = 'data/manifests/train.jsonl'
    dev_manifest = 'data/manifests/dev.jsonl'
    feature_dir_train = 'data/features/train'
    feature_dir_dev = 'data/features/dev'
    tokenizer_path = 'data/tokenizer/tokenizer.json'
    stats_path = 'data/features/global_stats.json'
    clips_dir = '/home/ortluk/ortluk-hub/common-voice-26-en-recovered/cv-corpus-26.0-2026-06-12/en'
    ckpt_dir = 'checkpoints/debug_run'
    dim = 128
    depth = 2
    batch = 2
    steps = 10
    max_duration = 8.0
    max_train_samples = 20
    eval_every = 5
    eval_samples = 5
    log_every = 2
    workers = 0
    threads = 2
    seed = 123
    blank_id = 4
    strict = True
    grad_shift = 0
    rail_rescale_threshold = 0.25
    blank_suppress = 0
    blank_suppress_steps = 1000
    blank_suppress_end = 1500
    blank_cap = -1
    rescale_from = None
    branch_shift = 0
    stop_on_head_collapse = False
    resume = False

cfg = Args()
print(f"Args: dim={cfg.dim}, depth={cfg.depth}", flush=True)

torch.manual_seed(cfg.seed)
torch.set_num_threads(cfg.threads)

print("Loading tokenizer...", flush=True)
tokenizer = Tokenizer.from_file(cfg.tokenizer_path)
print("Tokenizer loaded", flush=True)

print("Loading stats...", flush=True)
with open(cfg.stats_path, 'r') as f:
    stats = json.load(f)
mean = np.array(stats['mean'], dtype=np.float32)
std = np.array(stats['std'], dtype=np.float32)
n_mels = stats['n_mels']
print("Stats loaded", flush=True)

print("Creating train dataset...", flush=True)
train_ds = ASRDataset(
    manifest_path=cfg.train_manifest,
    feature_dir=cfg.feature_dir_train,
    tokenizer_path=cfg.tokenizer_path,
    stats_path=cfg.stats_path,
    clips_dir=cfg.clips_dir,
    max_duration=cfg.max_duration,
)
print(f"Train dataset size: {len(train_ds)}", flush=True)

if cfg.max_train_samples:
    train_ds.entries = train_ds.entries[:cfg.max_train_samples]
    print(f"Limited to {len(train_ds)} samples", flush=True)

train_loader = torch.utils.data.DataLoader(
    train_ds, batch_size=cfg.batch, shuffle=True, num_workers=cfg.workers,
    pin_memory=False, collate_fn=train_ds.collate, drop_last=True)
print("Train loader created", flush=True)

print("Creating dev dataset...", flush=True)
dev_ds = ASRDataset(
    manifest_path=cfg.dev_manifest,
    feature_dir=cfg.feature_dir_dev,
    tokenizer_path=cfg.tokenizer_path,
    stats_path=cfg.stats_path,
    max_duration=cfg.max_duration,
)
print(f"Dev dataset size: {len(dev_ds)}", flush=True)

print("Creating model...", flush=True)
model = IntCTCEncoder(dim=cfg.dim, depth=cfg.depth, blank_id=cfg.blank_id)
print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters", flush=True)

report = model.integer_state_report()
assert report["ok"], report
print("Integer state OK", flush=True)

ckpt_dir = os.path.join(os.getcwd(), cfg.ckpt_dir)
os.makedirs(ckpt_dir, exist_ok=True)
latest_path = os.path.join(ckpt_dir, "latest.pt")
print(f"Checkpoint dir: {ckpt_dir}", flush=True)

def evaluate(model, dataset, n_samples, blank_id):
    model.eval()
    with torch.no_grad():
        idxs = list(range(min(n_samples, len(dataset))))
        hyps, refs = [], []
        for i in idxs:
            item = dataset[i]
            feats = torch.from_numpy(item["features"]).unsqueeze(0)
            logits, exp = model((feats, int(item["feature_exp"])))
            # greedy decode (simplified)
            ids = logits[0].argmax(dim=-1).unique_consecutive()
            # remove blanks
            ids = [i for i in ids.tolist() if i != blank_id]
            hyp = tokenizer.decode(ids)
            hyps.append(hyp)
            refs.append(item["transcript"])
        # simple match accuracy
        correct = sum(1 for h, r in zip(hyps, refs) if h.strip() == r.strip())
        acc = correct / len(hyps) if hyps else 0
        return {"wer": 1-acc, "cer": 1-acc, "n": len(hyps)}

print("Starting training loop...", flush=True)
for step in range(1, cfg.steps+1):
    try:
        batch = next(iter(train_loader))
    except StopIteration:
        break
    print(f"Step {step}: got batch", flush=True)
    feats = batch["features"]
    fexp = int(batch["feature_exps"][0])  # assume same exp for simplicity
    print(f"  feats shape: {feats.shape}, fexp: {fexp}", flush=True)
    logits, lexp = model((feats, fexp))
    print(f"  logits shape: {logits.shape}, lexp: {lexp}", flush=True)
    # Dummy loss and backward
    loss = logits.float().mean()
    print(f"  loss: {loss.item()}", flush=True)
    loss.backward()
    # In real training we would quantize grad and call model.backward, but for now just zero grads
    model.zero_grad()
    if step % cfg.log_every == 0:
        print(f"Step {step} loss {loss.item():.4f}", flush=True)
    if step % cfg.eval_every == 0:
        print(f"Running evaluation at step {step}", flush=True)
        metrics = evaluate(model, dev_ds, cfg.eval_samples, cfg.blank_id)
        print(f"  Eval: WER {metrics['wer']:.3f} CER {metrics['cer']:.3f}", flush=True)

print("Training loop finished", flush=True)
# Save dummy checkpoint
torch.save({"model": model.state_dict()}, latest_path)
print("Checkpoint saved", flush=True)
