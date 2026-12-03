"""Stage-shared CTC training loop.

Pretraining and fine-tuning differ in data and quantisation, not in control flow:
the same loop runs fp32 over cached log-mels and, in stage two, wraps every
Conv1d/Linear in fake-quant from the first step and interleaves pretrain replay
batches.  Both stages write the same checkpoint format, so fine-tuning starts
from the pretrain checkpoint directly -- and because the wrapped layers keep the
parameter name ``weight``, that load is a checked ``strict=False`` rather than a
conversion script.  ``_load_checkpoint`` refuses anything missing that is not a
fake-quant buffer.

What the loop deliberately does not do is feature extraction for pretraining.  The
front-end runs once, offline: mel frames for three thousand hours are cheap to
store and expensive to recompute every epoch.  The fine-tune stage is the
exception, because its noise and reverb have to reach the *waveform* (see
``augment``), and it is cheaper to mix one 5 s window than to store an augmented
copy of every variant: ``augment.Augmenter`` runs once per window per epoch, so a
clip is a different room and a different SNR every time it comes round.

Lengths
-------
Every batch is a fixed window (``stt.shape``), but the window is padded at the
end of short utterances.  The encoder still emits logits over that padding, so
the CTC input lengths are the valid frame counts pushed through the same
convolution arithmetic the model uses -- otherwise the loss learns to transcribe
the padding.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random

import numpy as np
import torch
import torch.nn as nn

from . import augment, data, export, qat, replay, text
from . import model as model_module
from . import shape as shape_module


def _levenshtein(left: str, right: str) -> int:
    """Edit distance over characters; the inner loop is O(1) memory per row."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, char_left in enumerate(left, 1):
        current = [row]
        for column, char_right in enumerate(right, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (char_left != char_right),
                )
            )
        previous = current
    return previous[-1]


def cer(hypothesis: str, reference: str) -> float:
    """Character error rate against an empty reference is undefined; 1.0 is honest."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return _levenshtein(hypothesis, reference) / len(reference)


def _manifest_path(source: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(source)
    if path.is_dir():
        return path / "manifest.jsonl"
    return path if path.suffix else path / "manifest.jsonl"


def _take(stream, limit: int):
    for index, batch in enumerate(stream):
        if index >= limit:
            return
        yield batch


def learning_rate(step: int, total_steps: int, warmup_steps: int, peak: float) -> float:
    """Linear warmup, then cosine decay to 5% of peak.

    Warmup matters more here than in a vision net: the GRU sits above an
    untrained conv stack, and a full-rate first step is enough to drive it into
    a constant-output corner that CTC never leaves (every frame blank is a local
    minimum with a finite loss).
    """
    if warmup_steps > 0 and step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = min(max(step - warmup_steps, 0) / max(total_steps - warmup_steps, 1), 1.0)
    return peak * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _tensorise(batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = torch.from_numpy(batch["features"]).to(device)
    targets = torch.tensor(
        [index for row in batch["targets"] for index in row], dtype=torch.long
    )
    target_lengths = torch.tensor(
        [len(row) for row in batch["targets"]], dtype=torch.long
    )
    return features, targets, target_lengths


def _ctc_lengths(batch: dict, blocks: int, kernel: int) -> torch.Tensor:
    return torch.tensor(
        shape_module.input_steps(batch["input_frames"], blocks=blocks, kernel=kernel),
        dtype=torch.long,
    )


def _run_epoch(
    model: nn.Module,
    stream,
    criterion: nn.Module,
    optimiser: torch.optim.Optimizer,
    cfg: dict,
    device: torch.device,
    step: int,
    total_steps: int,
    blocks: int,
    kernel: int,
) -> tuple[float, int, int]:
    train_cfg = cfg.get("train", {})
    peak = float(train_cfg.get("peak_lr", 3e-4))
    warmup = int(train_cfg.get("warmup_steps", 500))
    clip = float(train_cfg.get("grad_clip", 5.0))

    model.train()
    total = 0.0
    seen = 0

    for batch in stream:
        features, targets, target_lengths = _tensorise(batch, device)
        logits = model(features)
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
        lengths = _ctc_lengths(batch, blocks, kernel).clamp(min=1, max=log_probs.shape[0])

        loss = criterion(log_probs, targets, lengths, target_lengths)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, total_steps, warmup, peak)
        optimiser.step()

        step += 1
        seen += 1
        total += float(loss.item())

    if seen == 0:
        raise RuntimeError("training stream produced no batches")
    return total / seen, seen, step


def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    targets: str,
    device: torch.device,
    blocks: int,
    kernel: int,
) -> dict:
    """CTC loss plus greedy-decoded character error rate.

    CER is compared against the *normalised* transcript.  Raw manifests say
    "Main St." and the model is trained to emit "main street"; counting the
    difference as an error would report a normalisation gap as an accuracy loss.
    """
    model.eval()
    losses: list[float] = []
    errors = 0.0
    characters = 0
    examples = 0

    with torch.no_grad():
        for batch in loader:
            features, target_ids, target_lengths = _tensorise(batch, device)
            logits = model(features)
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            lengths = _ctc_lengths(batch, blocks, kernel).clamp(min=1, max=log_probs.shape[0])

            losses.append(float(criterion(log_probs, target_ids, lengths, target_lengths)))
            predictions = logits.argmax(dim=-1)
            for row, length, transcript in zip(predictions, lengths, batch["texts"]):
                hypothesis = text.decode(row[: int(length)].tolist())
                reference = text.normalise(transcript, targets).text
                errors += _levenshtein(hypothesis, reference)
                characters += len(reference)
                examples += 1

    return {
        "loss": sum(losses) / max(len(losses), 1),
        "cer": errors / max(characters, 1),
        "examples": examples,
    }


def _checkpoint(model, cfg: dict, epoch: int, metrics: dict, quantised: bool) -> dict:
    return {
        "model": model.state_dict(),
        "stage": cfg.get("stage"),
        "epoch": epoch,
        "metrics": metrics,
        "vocab_fingerprint": text.vocab_fingerprint(),
        "vocab_version": text.VOCAB_VERSION,
        "qat": quantised,
        "shape": dict(cfg.get("shape", {})),
    }


def _load_checkpoint(model: nn.Module, path: str, device: torch.device) -> int:
    """Load a checkpoint from either stage and return the next epoch number.

    A pretrain checkpoint has no fake-quant buffers; a fine-tune one does.  The
    parameter names are identical either way, so the only acceptable gap is the
    buffers, and anything else means the checkpoint does not describe this model.
    """
    payload = torch.load(path, map_location=device)
    stored = payload.get("vocab_fingerprint")
    if stored != text.vocab_fingerprint():
        raise ValueError(
            f"{path} was trained with vocabulary {stored}, this code has "
            f"{text.vocab_fingerprint()}; the output head would be meaningless"
        )

    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    stray = [name for name in missing if ".a_quant." not in name and ".w_quant." not in name]
    if stray or unexpected:
        raise ValueError(
            f"{path} does not fit this model: missing {stray}, unexpected {list(unexpected)}"
        )
    return int(payload.get("epoch", 0)) + 1


def train(
    cfg: dict,
    manifest: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    device: str | None = None,
    resume: str | None = None,
) -> dict:
    """Run one stage.  Returns a summary and writes checkpoints into ``out_dir``."""
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_cfg = cfg.get("train", {})
    seed = int(train_cfg.get("seed", 0))
    rng = np.random.default_rng(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    window = shape_module.Window.from_config(cfg.get("shape", {}))
    n_mels = int(cfg["model"]["n_mels"])
    blocks = len(tuple(cfg["model"].get("channels", (128, 160))))
    kernel = int(cfg["model"].get("kernel", 5))
    resolved = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model = model_module.build_model(cfg["model"], text.VOCAB_SIZE).to(resolved)

    quantised = bool(cfg.get("qat", {}).get("enabled"))
    if quantised:
        wrapped = qat.enable_qat(model, qat.build_qat_plan(cfg["qat"]))
        if not wrapped:
            raise RuntimeError("QAT is enabled but no Conv1d or Linear was wrapped")
        if cfg["qat"].get("assert_live", True):
            qat.assert_qat_live(model)

    start_epoch = _load_checkpoint(model, resume, resolved) if resume else 0

    examples = data.read_manifest(manifest)
    split_by = str(train_cfg.get("val_split", "speaker"))
    split = data.split_examples(
        examples, float(train_cfg.get("val_fraction", 0.05)), seed, by=split_by
    )

    # Decoded once, before the loop: a config that promises car noise with no
    # folder to take it from fails here, not after an epoch of clean audio.
    augmenter = augment.Augmenter.from_config(cfg, seed=seed)
    # Validation keeps one draw for the whole run so its loss is comparable between
    # epochs -- a validation set that re-drew its noise every epoch would report
    # the draw's difficulty as much as the model's progress.
    val_augmenter = augmenter.with_seed([seed, 1])

    ratio = float(cfg.get("replay", {}).get("ratio", 0.0)) if quantised else 0.0
    replay_examples: list[data.Example] = []
    if ratio:
        replay_examples = data.read_manifest(_manifest_path(cfg["replay"]["source"]))
        if not replay_examples:
            raise ValueError("replay is configured but the replay manifest is empty")

    batch_size = int(train_cfg.get("batch_size", 16))
    epochs = int(train_cfg.get("epochs", 20))
    steps_per_epoch = math.ceil(len(split["train"]) / batch_size)
    cap = train_cfg.get("max_steps_per_epoch")
    if cap:
        steps_per_epoch = min(steps_per_epoch, int(cap))
    if steps_per_epoch < 1:
        raise ValueError(f"{manifest} has no training examples")

    # Replay adds batches, and the schedule has to count them or the cosine never
    # reaches its floor.
    per_epoch = steps_per_epoch if not ratio else math.ceil(steps_per_epoch / (1.0 - ratio))
    total_steps = max(per_epoch * max(epochs - start_epoch, 1), 1)

    def replay_stream():
        # No augmenter: replay rows are cached log-mels, and the replay corpus is
        # the clean condition that stage one was trained on.
        return data.batches(
            replay_examples, batch_size, window, n_mels=n_mels, rng=rng, shuffle=True
        )

    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("peak_lr", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    criterion = nn.CTCLoss(blank=text.BLANK, reduction="mean", zero_infinity=True)

    history: list[dict] = []
    best = float("inf")
    step = 0

    for epoch in range(start_epoch, epochs):
        primary = _take(
            data.batches(
                split["train"],
                batch_size,
                window,
                n_mels=n_mels,
                rng=rng,
                shuffle=True,
                augmenter=augmenter,
            ),
            steps_per_epoch,
        )
        stream = replay.mix_replay(primary, replay_stream, ratio) if ratio else primary
        train_loss, batches, step = _run_epoch(
            model, stream, criterion, optimiser, cfg, resolved, step, total_steps, blocks, kernel
        )

        metrics = evaluate(
            model,
            data.batches(
                split["val"],
                batch_size,
                window,
                n_mels=n_mels,
                rng=None,
                shuffle=False,
                augmenter=val_augmenter,
            ),
            criterion,
            cfg.get("text", {}).get("targets", "spoken"),
            resolved,
            blocks,
            kernel,
        )

        record = {
            "epoch": epoch,
            "batches": batches,
            "train_loss": round(train_loss, 6),
            "val_loss": round(metrics["loss"], 6),
            "val_cer": round(metrics["cer"], 6),
            "lr": learning_rate(step, total_steps, int(train_cfg.get("warmup_steps", 500)), float(train_cfg.get("peak_lr", 3e-4))),
        }
        history.append(record)
        print(json.dumps(record), flush=True)

        torch.save(_checkpoint(model, cfg, epoch, record, quantised), out / "last.pt")
        if metrics["loss"] < best:
            best = metrics["loss"]
            torch.save(_checkpoint(model, cfg, epoch, record, quantised), out / "best.pt")

    finalised = None
    if quantised:
        # Fold BatchNorm first, then record the encodings: a scale taken before
        # the fold describes a weight the converter never sees.
        model = qat.convert_qat(model)
        qparams = qat.collect_qparams(model, text.VOCAB_SIZE)
        export.save_qparams(qparams, str(out / "qparams.json"))
        torch.save(
            _checkpoint(model, cfg, history[-1]["epoch"], history[-1], quantised),
            out / "final_int.pt",
        )

        # The wrappers have done their job once the encodings are recorded;
        # leaving them on traces their rounding into the graph as well.
        stripped = qat.strip_qat(model)
        float_path = export.export_float_onnx(
            model,
            str(out / "model_float.onnx"),
            n_mels=n_mels,
            frames=window.frames,
            batch=window.batch,
            static=True,
        )
        qdq_path = export.insert_qdq(float_path, str(out / "model_qdq.onnx"), qparams)
        overrides = export.build_quantization_overrides(qparams, qdq_path)
        export.assert_overrides_resolve(qdq_path, overrides)
        export.save_quantization_overrides(
            overrides, str(out / "quantization_overrides.json")
        )
        report = export.assert_encodings_survive(qdq_path, qparams)

        finalised = {
            "checkpoint": str(out / "final_int.pt"),
            "qparams": str(out / "qparams.json"),
            "onnx": qdq_path,
            "overrides": str(out / "quantization_overrides.json"),
            "quantised_modules": len(qparams["modules"]),
            "stripped_modules": stripped,
            "in_graph_modules": sorted(report["modules"]),
            "deferred_modules": report["deferred"],
        }

    summary = {
        "stage": cfg.get("stage"),
        "device": str(resolved),
        "window": {
            "frames": window.frames,
            "seconds": round(window.seconds, 3),
            "ctc_steps": window.steps(blocks=blocks, kernel=kernel),
        },
        "examples": {
            "train": len(split["train"]),
            "val": len(split["val"]),
            "replay": len(replay_examples),
        },
        # Recorded because a clip-level split on a one-speaker corpus reports a
        # validation CER that is partly memorisation, and that has to be visible.
        "val_split": split_by,
        # What the fine-tune mix actually was, so a run is readable without the
        # config file it was launched with.
        "augment": augmenter.describe(),
        "quantised": quantised,
        "replay_ratio": ratio,
        "best_val_loss": None if best == float("inf") else best,
        "history": history,
        "finalised": finalised,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one CTC stage.")
    parser.add_argument("--config", required=True, help="stage config, e.g. src/configs/finetune.json")
    parser.add_argument("--manifest", required=True, help="JSONL manifest of cached features")
    parser.add_argument("--out", required=True, help="run directory for checkpoints")
    parser.add_argument("--resume", default=None, help="checkpoint from an earlier epoch or stage")
    parser.add_argument("--device", default=None, help="cpu or cuda")
    parser.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    arguments = parser.parse_args(argv)

    cfg = json.loads(pathlib.Path(arguments.config).read_text(encoding="utf-8"))
    if arguments.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = arguments.epochs

    summary = train(cfg, arguments.manifest, arguments.out, arguments.device, arguments.resume)
    print(json.dumps({key: summary[key] for key in ("stage", "window", "examples", "best_val_loss")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
