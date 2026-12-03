"""Window arithmetic, splits and a real training run on synthetic caches.

The point of the smoke test is that the loop has executed: an unexecuted
"trainer" that imports cleanly proves nothing about the CTC shapes, the padded
window lengths or the checkpoint format the fine-tune has to read.

Run either with pytest or directly: ``python src/tests/test_train.py``.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from stt import data, preprocess, shape, text
from stt import train as trainer

N_MELS = 8
FRAMES = 40
CHANNELS = (8,)
KERNEL = 3

TEXTS = ["play", "stop", "next", "back", "mute", "louder", "pause", "again"]

MODEL_CFG = {
    "n_mels": N_MELS,
    "vocab_size": text.VOCAB_SIZE,
    "channels": list(CHANNELS),
    "gru_hidden": 0,
    "dropout": 0.0,
    "kernel": KERNEL,
}

QAT_CFG = {
    "enabled": True,
    "default": {"weight_bits": 8, "act_bits": 8},
    "assert_live": True,
}

TRAIN_CFG = {
    "batch_size": 2,
    "epochs": 2,
    "peak_lr": 1e-2,
    "warmup_steps": 1,
    "weight_decay": 0.0,
    "grad_clip": 5.0,
    "val_fraction": 0.34,
    "seed": 0,
}


def _manifest(
    directory: pathlib.Path, rows: int, speakers: int, name: str = "manifest.jsonl"
) -> pathlib.Path:
    """Write a manifest plus the feature files it points at."""
    path = directory / name
    with path.open("w", encoding="utf-8") as handle:
        for index in range(rows):
            frames = 32 + (index % 3) * 16
            features = directory / f"{path.stem}_{index}.npy"
            generator = np.random.RandomState(index)
            np.save(features, generator.randn(frames, N_MELS).astype(np.float32))
            handle.write(
                json.dumps(
                    {
                        "id": f"{path.stem}-{index}",
                        "speaker": f"speaker-{index % speakers}",
                        "text": TEXTS[index % len(TEXTS)],
                        "features": features.name,
                        "seconds": round(frames * shape.HOP_SECONDS, 2),
                    }
                )
                + "\n"
            )
    return path


def _pcm_manifest(
    directory: pathlib.Path, rows: int, speakers: int, name: str = "pcm.jsonl", seconds: float = 0.5
) -> pathlib.Path:
    """Write a fine-tune manifest whose rows point at PCM, as the cache writer does."""
    path = directory / name
    samples = int(round(seconds * preprocess.SAMPLE_RATE))
    times = np.arange(samples, dtype=np.float32) / preprocess.SAMPLE_RATE
    with path.open("w", encoding="utf-8") as handle:
        for index in range(rows):
            media = directory / f"{path.stem}_{index}.npy"
            tone = 0.2 * np.sin(2.0 * np.pi * (300.0 + 40.0 * index) * times)
            np.save(media, tone.astype(np.float16))
            handle.write(
                json.dumps(
                    {
                        "id": f"{path.stem}-{index}",
                        "speaker": f"speaker-{index % speakers}",
                        "text": TEXTS[index % len(TEXTS)],
                        "kind": "pcm",
                        "media": media.name,
                        "seconds": seconds,
                    }
                )
                + "\n"
            )
    return path


def test_window_matches_the_encoder_arithmetic() -> None:
    """500 frames is 5 s at a 10 ms hop, and two stride-2 blocks make it 125 steps."""
    assert shape.ctc_steps(500) == 125, shape.ctc_steps(500)
    assert shape.Window.from_seconds(5.0).frames == 500
    assert shape.Window.from_seconds(5.0).seconds == 5.0
    assert shape.input_steps([500, 250], blocks=1, kernel=5) == [250, 125]
    for frames in (40, 500, 501):
        assert shape.ctc_steps(frames) >= 1


def test_fit_window_pads_with_the_quietest_frame() -> None:
    array = np.full((10, N_MELS), 5.0, dtype=np.float32)
    array[4] = -2.0
    window, valid = data.fit_window(array, 24)
    assert window.shape == (24, N_MELS), window.shape
    assert valid == 10, valid
    assert np.allclose(window[10:], -2.0), window[10:].max()


def test_fit_window_crops_without_changing_the_length() -> None:
    array = np.arange(60 * N_MELS, dtype=np.float32).reshape(60, N_MELS)
    window, valid = data.fit_window(array, 24, np.random.default_rng(0))
    assert window.shape == (24, N_MELS)
    assert valid == 24


def test_speaker_split_never_shares_a_voice() -> None:
    with tempfile.TemporaryDirectory() as folder:
        examples = data.read_manifest(_manifest(pathlib.Path(folder), rows=12, speakers=4))
    split = data.speaker_split(examples, 0.5, seed=0)
    assert split["train"] and split["val"], "one side of the split is empty"
    assert not ({e.speaker for e in split["train"]} & {e.speaker for e in split["val"]})


def test_single_speaker_corpus_can_still_split_by_clip() -> None:
    with tempfile.TemporaryDirectory() as folder:
        examples = data.read_manifest(_manifest(pathlib.Path(folder), rows=9, speakers=1))
        try:
            data.speaker_split(examples, 0.34, seed=0)
        except ValueError:
            pass
        else:
            raise AssertionError("speaker split accepted a one-speaker corpus")
        split = data.split_examples(examples, 0.34, seed=0, by="clip")
    assert split["train"] and split["val"]


def test_learning_rate_warms_up_then_decays() -> None:
    peak = 1e-3
    assert trainer.learning_rate(0, 1000, 100, peak) < trainer.learning_rate(99, 1000, 100, peak)
    assert trainer.learning_rate(100, 1000, 100, peak) > trainer.learning_rate(999, 1000, 100, peak)
    assert trainer.learning_rate(9999, 1000, 0, peak) == 0.05 * peak


def test_cer_counts_character_edits() -> None:
    assert trainer.cer("main street", "main street") == 0.0
    assert abs(trainer.cer("main streat", "main street") - 1 / 11) < 1e-12
    assert trainer.cer("", "") == 0.0


def test_finetune_stage_trains_and_finalises() -> None:
    """A full QAT epoch with replay, then the int-weight artefacts."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        manifest = _manifest(root, rows=12, speakers=3)
        replay_manifest = _manifest(root, rows=6, speakers=2, name="replay.jsonl")
        out = root / "run"

        cfg = {
            "stage": "finetune",
            "model": MODEL_CFG,
            "shape": {"frames": FRAMES, "batch": 1},
            "qat": QAT_CFG,
            "replay": {"ratio": 0.25, "source": replay_manifest},
            "train": TRAIN_CFG,
        }
        summary = trainer.train(cfg, manifest, out, device="cpu")

        assert summary["quantised"] is True
        assert summary["window"]["ctc_steps"] == shape.ctc_steps(
            FRAMES, blocks=len(CHANNELS), kernel=KERNEL
        )
        assert summary["val_split"] == "speaker"
        assert len(summary["history"]) == 2, summary["history"]
        assert all(record["train_loss"] > 0 for record in summary["history"])

        for name in (
            "last.pt",
            "best.pt",
            "final_int.pt",
            "qparams.json",
            "summary.json",
            "model_float.onnx",
            "model_qdq.onnx",
            "quantization_overrides.json",
        ):
            assert (out / name).exists(), name

        qparams = json.loads((out / "qparams.json").read_text(encoding="utf-8"))
        assert qparams["vocab_size"] == text.VOCAB_SIZE
        assert "head" in qparams["modules"], sorted(qparams["modules"])
        assert "encoder.0.conv" in qparams["modules"], sorted(qparams["modules"])

        finalised = summary["finalised"]
        assert finalised["quantised_modules"] == len(qparams["modules"])
        # Both layers are 8-bit here, so both travel inside the graph.
        assert finalised["in_graph_modules"] == ["encoder.0.conv", "head"], finalised
        assert finalised["deferred_modules"] == {}, finalised
        assert finalised["stripped_modules"] == ["encoder.0.conv", "head"], finalised

        # The converter-bound graph is static and carries no fake-quant residue.
        import onnx

        graph = onnx.load(finalised["onnx"]).graph
        operations = {node.op_type for node in graph.node}
        assert "Round" not in operations and "Clip" not in operations, operations
        input_shape = [dim.dim_value for dim in graph.input[0].type.tensor_type.shape.dim]
        assert input_shape == [1, FRAMES, N_MELS], input_shape


def test_finetune_trains_from_a_pcm_cache_with_logmel_replay() -> None:
    """The stage-two data path: PCM fine-tune clips mixed with log-mel replay.

    This is the pairing the real fine-tune uses, and the two manifests are in
    different domains -- waveform for the fine-tune set, cached log-mels for the
    replay -- so a batch builder that only understands one of them fails here.
    """
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        manifest = _pcm_manifest(root, rows=8, speakers=2)
        replay_manifest = _manifest(root, rows=4, speakers=2, name="replay.jsonl")
        out = root / "run"

        cfg = {
            "stage": "finetune",
            "model": MODEL_CFG,
            "shape": {"frames": FRAMES, "batch": 1},
            "qat": QAT_CFG,
            "replay": {"ratio": 0.25, "source": replay_manifest},
            "train": {**TRAIN_CFG, "epochs": 1},
        }
        summary = trainer.train(cfg, manifest, out, device="cpu")

        assert summary["examples"]["replay"] == 4, summary["examples"]
        assert len(summary["history"]) == 1, summary["history"]
        record = summary["history"][0]
        assert np.isfinite(record["train_loss"]) and record["train_loss"] > 0, record
        assert np.isfinite(record["val_cer"]), record
        assert summary["finalised"]["quantised_modules"] > 0, summary["finalised"]
        # The crop is a waveform crop: 40 frames at a 10 ms hop is 0.4 s of a
        # 0.5 s clip, so the window came from real audio rather than from padding.
        assert (out / "model_qdq.onnx").exists()


def _augment_dirs(root: pathlib.Path) -> dict:
    """A noise bed, an RIR and the ``augment`` block that names them.

    Written as WAV files rather than as arrays because the trainer loads them
    through ``augment.load_beds``, which decodes whatever the user recorded.
    """
    import soundfile

    generator = np.random.default_rng(3)
    noise = root / "noise"
    rir = root / "rir"
    noise.mkdir(parents=True, exist_ok=True)
    rir.mkdir(parents=True, exist_ok=True)
    bed = 0.1 * generator.standard_normal(32000).astype(np.float32)
    decay = np.exp(-np.arange(1600) / 240.0)
    room = (generator.standard_normal(1600) * decay).astype(np.float32)
    soundfile.write(str(noise / "cabin.wav"), bed, 32000)
    soundfile.write(str(rir / "cabin.wav"), room, 32000)
    return {
        "noise_beds": str(noise),
        "rir": str(rir),
        "snr_db": [5, 20],
        "p_noise": 1.0,
        "p_rir": 1.0,
        "stage": "waveform",
    }


def test_finetune_augments_every_epoch_without_touching_the_cache() -> None:
    """The stage-two mix runs in the loop: the cached PCM is still dry afterwards."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        manifest = _pcm_manifest(root, rows=8, speakers=2)
        before = {
            example.media: example.media.read_bytes()
            for example in data.read_manifest(manifest)
        }
        out = root / "run"

        cfg = {
            "stage": "finetune",
            "model": MODEL_CFG,
            "shape": {"frames": FRAMES, "batch": 1},
            "qat": QAT_CFG,
            "augment": _augment_dirs(root),
            "train": TRAIN_CFG,
        }
        summary = trainer.train(cfg, manifest, out, device="cpu")

        assert summary["augment"]["active"] is True, summary["augment"]
        assert summary["augment"]["noise_beds"] == 1, summary["augment"]
        assert summary["augment"]["rirs"] == 1, summary["augment"]
        assert summary["augment"]["snr_db"] == [5.0, 20.0], summary["augment"]
        for record in summary["history"]:
            assert np.isfinite(record["train_loss"]), record
        # Augmentation is a training-time operation: rewriting the cache would put
        # the reverb back on every epoch twice over.
        for path, payload in before.items():
            assert path.read_bytes() == payload, f"{path.name} was rewritten by training"


def test_finetune_without_an_augment_block_is_clean_and_says_so() -> None:
    """No block is a legitimate config, and the summary must not claim otherwise."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        manifest = _pcm_manifest(root, rows=6, speakers=2)
        cfg = {
            "stage": "finetune",
            "model": MODEL_CFG,
            "shape": {"frames": FRAMES, "batch": 1},
            "qat": QAT_CFG,
            "train": {**TRAIN_CFG, "epochs": 1},
        }
        summary = trainer.train(cfg, manifest, root / "run", device="cpu")
    assert summary["augment"]["active"] is False, summary["augment"]
    assert summary["augment"]["noise_beds"] == 0, summary["augment"]


def test_pcm_and_logmel_windows_come_from_the_same_manifest_reader() -> None:
    """Both kinds reach ``collate`` as ``[frames, n_mels]`` float32."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        pcm = data.read_manifest(_pcm_manifest(root, rows=2, speakers=1))[0]
        logmel = data.read_manifest(_manifest(root, rows=2, speakers=1))[0]
        assert pcm.kind == "pcm" and logmel.kind == "logmel", (pcm.kind, logmel.kind)

        window = shape.Window(frames=FRAMES)
        for example in (pcm, logmel):
            batch = data.collate([example], window, n_mels=N_MELS)
            assert batch["features"].shape == (1, FRAMES, N_MELS), (example.kind, batch["features"].shape)
            assert batch["features"].dtype == np.float32, batch["features"].dtype
            assert np.isfinite(batch["features"]).all(), example.kind


def test_pretrain_checkpoint_resumes_into_the_qat_model() -> None:
    """Stage two starts from stage one's checkpoint; the buffers must not block it."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        manifest = _manifest(root, rows=12, speakers=3)

        pretrain_cfg = {
            "stage": "pretrain",
            "model": MODEL_CFG,
            "shape": {"frames": FRAMES, "batch": 1},
            "qat": {"enabled": False},
            "train": {**TRAIN_CFG, "epochs": 1},
        }
        trainer.train(pretrain_cfg, manifest, root / "pretrain", device="cpu")
        assert not (root / "pretrain" / "qparams.json").exists(), "fp32 stage wrote encodings"

        finetune_cfg = {
            "stage": "finetune",
            "model": MODEL_CFG,
            "shape": {"frames": FRAMES, "batch": 1},
            "qat": QAT_CFG,
            "train": {**TRAIN_CFG, "epochs": 2},
        }
        summary = trainer.train(
            finetune_cfg,
            manifest,
            root / "finetune",
            device="cpu",
            resume=str(root / "pretrain" / "last.pt"),
        )

    assert [record["epoch"] for record in summary["history"]] == [1], summary["history"]
    assert summary["quantised"] is True


def test_checkpoint_from_another_vocabulary_is_refused() -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        manifest = _manifest(root, rows=6, speakers=2)
        cfg = {
            "stage": "pretrain",
            "model": MODEL_CFG,
            "shape": {"frames": FRAMES, "batch": 1},
            "qat": {"enabled": False},
            "train": {**TRAIN_CFG, "epochs": 1},
        }
        trainer.train(cfg, manifest, root / "run", device="cpu")

        import torch

        payload = torch.load(root / "run" / "last.pt", map_location="cpu")
        payload["vocab_fingerprint"] = "not-the-same"
        torch.save(payload, root / "run" / "forged.pt")

        import torch.nn as nn

        model = nn.Linear(1, 1)
        try:
            trainer._load_checkpoint(model, str(root / "run" / "forged.pt"), torch.device("cpu"))
        except ValueError:
            return
    raise AssertionError("a checkpoint from a different vocabulary was accepted")


def main() -> int:
    failures = 0
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
            except Exception as error:  # noqa: BLE001 - test runner
                failures += 1
                print(f"FAIL {name}: {type(error).__name__}: {error}")
            else:
                print(f"ok   {name}")
    print(f"\n{'FAILED' if failures else 'PASSED'}: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
