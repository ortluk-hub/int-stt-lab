import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.asr_dataset import ASRDataset
from src.eval.wer import greedy_decode_ids, batch_metrics
from src.model_wide.int_ctc_encoder_wide import IntCTCEncoder
from src.model.int_layers import float_to_int8, int8_to_float
from src.train import instrumentation as inst

DEFAULT_CLIPS = "/home/ortluk/ortluk-hub/common-voice-26-en-recovered/cv-corpus-26.0-2026-06-12/en"

def get_parser():
    parser = argparse.ArgumentParser(description="Integer-only CTC training loop for sentence-level ASR (CPU).")
    parser.add_argument("--train-manifest", default="data/manifests/train.jsonl")
    parser.add_argument("--dev-manifest", default="data/manifests/dev.jsonl")
    parser.add_argument("--feature-dir-train", default="data/features/train")
    parser.add_argument("--feature-dir-dev", default="data/features/dev")
    parser.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    parser.add_argument("--stats", default="data/features/global_stats.json")
    parser.add_argument("--clips-dir", default=DEFAULT_CLIPS)
    parser.add_argument("--ckpt-dir", default="checkpoints/int-ctc")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--max-duration", type=float, default=8.0)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blank-id", type=int, default=4)
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad-shift", type=int, default=0,
                       help="integer LR: extra right-shift on quantized gradients (0 = run-1 behavior)")
    parser.add_argument("--rail-rescale-threshold", type=float, default=0.25,
                       help="weight-rail management (D-004): rescale tensor value-preserving "\
                            "(codes>>1, weight_exp+1) when at-rail code fraction >= threshold; 0 disables")
    parser.add_argument("--blank-suppress", type=int, default=0,
                       help="anti-collapse objective shaping (D-006 option A): code offset subtracted "\
                            "from the head's blank-column logits in the training CTC loss; 0 disables")
    parser.add_argument("--blank-suppress-steps", type=int, default=1000,
                       help="full blank-suppress offset until this step")
    parser.add_argument("--blank-suppress-end", type=int, default=1500,
                       help="half offset until this step, zero after")
    parser.add_argument("--blank-cap", type=int, default=-1,
                       help="anti-shortcut shaping (D-008 option A): clamp the blank logit at "\
                            "max(non-blank)+K codes per frame, identically in training and eval; "\
                            "-1 disables")
    parser.add_argument("--rescale-from", default=None,
                       help="healthy run's metrics.jsonl; derive per-block exponent targets from it")
    parser.add_argument("--branch-shift", type=int, default=0,
                       help="scale residual branch by 2^-k before the add (0 = off)")
    parser.add_argument("--stop-on-head-collapse", action="store_true",
                       help="early stop when head top1-top2 ties on >=99% of frames")
    parser.add_argument("--resume", action="store_true")
    return parser

if __name__ == "__main__":
    parser = get_parser()
    print(parser.format_help())
