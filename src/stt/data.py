"""Reading the cached feature manifests both stages train from.

The front-end runs once, offline.  Pretraining caches log-mel frames; fine-tuning
caches PCM instead, because noise and reverb have to be mixed onto the waveform
-- convolving a spectrogram means convolving magnitudes that have already thrown
the phase away.  This module is the training-side half of that contract: it reads
what the front-end wrote, and hands the trainer fixed-width windows.

The window is fixed by the deployment target, not by the data (see
``stt.shape``), so every example is cut or padded to the same length here rather
than in the model.  Cropping at random during training and at the centre during
evaluation is deliberate: a centred crop on every epoch would teach the model
that the interesting audio is always in the middle.

A manifest row is either ``kind: "logmel"`` (the pretrain cache, ``features``) or
``kind: "pcm"`` (the fine-tune cache, ``media``).  Both end up as log-mel frames
before the model sees them; the difference is that PCM is turned into frames here,
at window time.  That is what lets the fine-tune stage cache raw audio without
any second cache: the front-end runs per batch instead of once, which is cheap
because the fine-tune corpus is small, and it means a fixed 5 s window is a
waveform crop rather than a crop of already-windowed frames.

It is also where the per-epoch augmentation goes.  ``collate`` hands each PCM
window to an ``stt.augment.Augmenter`` before the mel front-end runs, so the clip
on disk stays dry and a clip is a new room and a new SNR every epoch.  Log-mel rows
are never augmented: they are spectrograms, reverb is a convolution, and the replay
corpus is deliberately the clean condition the pretrain stage trained on.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass

import numpy as np

from . import shape, text

#: Manifest kinds this reader understands.  ``logmel`` is the pretrain cache,
#: ``pcm`` the fine-tune one.
KINDS = ("logmel", "pcm")


@dataclass(frozen=True)
class Example:
    """One utterance in a manifest.

    ``media`` is the cached file the row points at: a ``[frames, n_mels]`` log-mel
    array for ``kind="logmel"``, a 1-D float16 PCM array for ``kind="pcm"``.
    """

    id: str
    speaker: str
    text: str
    media: pathlib.Path
    seconds: float = 0.0
    kind: str = "logmel"


def _resolve(root: pathlib.Path, value: str) -> pathlib.Path:
    path = pathlib.Path(value)
    return path if path.is_absolute() else (root / path)


def read_manifest(path: str | pathlib.Path, root: str | pathlib.Path | None = None) -> list[Example]:
    """Parse a JSONL manifest of ``id, speaker, text`` rows plus their cached file.

    The file column is ``features`` for a log-mel cache and ``media`` for a PCM one;
    a row that names neither is refused, because a manifest that cannot point at
    its data is not one.  Paths are resolved relative to the manifest's own folder,
    so a manifest stays valid when its directory is moved.
    """
    manifest = pathlib.Path(path)
    base = manifest.parent if root is None else pathlib.Path(root)

    examples: list[Example] = []
    seen: set[str] = set()
    with manifest.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            kind = str(row.get("kind", "logmel"))
            if kind not in KINDS:
                raise ValueError(f"{manifest}:{number}: unknown kind {kind!r}")
            column = "media" if kind == "pcm" else "features"
            value = row.get(column) or row.get("media") or row.get("features")
            if value is None:
                raise ValueError(
                    f"{manifest}:{number}: no cached file; expected {'media' if kind == 'pcm' else 'features'}"
                )
            try:
                example = Example(
                    id=str(row["id"]),
                    speaker=str(row["speaker"]),
                    text=str(row["text"]),
                    media=_resolve(base, str(value)),
                    seconds=float(row.get("seconds", 0.0)),
                    kind=kind,
                )
            except KeyError as error:
                raise ValueError(f"{manifest}:{number}: missing field {error}") from None
            if not example.text.strip():
                raise ValueError(f"{manifest}:{number}: empty transcript")
            if example.id in seen:
                raise ValueError(f"{manifest}:{number}: duplicate id {example.id!r}")
            seen.add(example.id)
            examples.append(example)

    if not examples:
        raise ValueError(f"{manifest} contains no examples")
    return examples


def _score(seed: int, key: str) -> float:
    """Deterministic number in [0, 1) for a group key."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2**32


def _held_out(groups: list[str], val_fraction: float, seed: int) -> set[str]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction!r}")

    unique = sorted(set(groups))
    if len(unique) < 2:
        raise ValueError(
            f"a held-out split needs at least 2 distinct groups, got {len(unique)}"
        )

    scores = {group: _score(seed, group) for group in unique}
    ranked = sorted(unique, key=lambda group: scores[group])
    held = {group for group in unique if scores[group] < val_fraction}
    # Hashing gives approximately val_fraction; rounding can empty either side on
    # a small corpus, and an empty split is useless rather than merely imperfect.
    if not held:
        held = {ranked[0]}
    if len(held) == len(unique):
        held.discard(ranked[-1])
    return held


def split_examples(
    examples: list[Example], val_fraction: float = 0.05, seed: int = 0, by: str = "speaker"
) -> dict[str, list[Example]]:
    """Partition utterances into train/val by speaker or by clip.

    ``by="speaker"`` is the default and the only honest choice for Common Voice:
    contributors appear in dozens of clips each, so splitting clips would put the
    same voice on both sides and the validation number would be mostly
    memorisation of that voice -- the one thing that does not transfer to a
    driver in a car.

    ``by="clip"`` exists for the fine-tune domain, where the corpus may be one
    person in one car: a speaker split is impossible there, and refusing to train
    is worse than a split whose optimism the summary records.
    """
    if by == "speaker":
        groups = [example.speaker for example in examples]
    elif by == "clip":
        groups = [example.id for example in examples]
    else:
        raise ValueError(f"split must be by 'speaker' or 'clip', got {by!r}")

    held = _held_out(groups, val_fraction, seed)
    return {
        "train": [
            example for example, group in zip(examples, groups) if group not in held
        ],
        "val": [example for example, group in zip(examples, groups) if group in held],
    }


def speaker_split(
    examples: list[Example], val_fraction: float = 0.05, seed: int = 0
) -> dict[str, list[Example]]:
    """Speaker-disjoint split; see ``split_examples``."""
    return split_examples(examples, val_fraction, seed, by="speaker")


def load_features(path: str | pathlib.Path, n_mels: int | None = None) -> np.ndarray:
    """Load one cached ``[frames, n_mels]`` log-mel array as float32."""
    array = np.load(path, mmap_mode="r")
    if array.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D feature array, got shape {array.shape}")
    if n_mels is not None and array.shape[1] != n_mels:
        raise ValueError(f"{path}: {array.shape[1]} mels, model expects {n_mels}")
    return np.asarray(array, dtype=np.float32)


def load_pcm(path: str | pathlib.Path) -> np.ndarray:
    """Load one cached PCM array as 1-D float32."""
    array = np.load(path)
    if array.ndim != 1:
        raise ValueError(f"{path}: expected 1-D PCM samples, got shape {array.shape}")
    return np.asarray(array, dtype=np.float32)


def pcm_window(
    pcm: np.ndarray,
    frames: int,
    rng: np.random.Generator | None = None,
    n_mels: int = 40,
    augmenter=None,
) -> tuple[np.ndarray, int]:
    """Cut or pad one PCM clip to ``frames`` mel frames and run the front-end.

    Short audio is padded with silence rather than with a repeated frame: in the
    waveform domain real silence is what the device will actually be handed, and
    training on it teaches the blank output the decoder relies on.  The padded
    frames count as valid input too -- they are 2 s of quiet rather than 2 s of
    unknown, and CTC should see the whole window.

    ``augmenter`` runs on the window rather than on the file: the crop is the audio
    the model will actually see, so reverb is convolved onto exactly that and the
    padded silence is noise-filled the way an idle car cabin is.  It draws from its
    own generator, so a fresh variant per call -- per epoch -- is the default.

    The mel front-end is imported here, not at module scope, because
    ``stt.preprocess`` imports this module: the cache writer writes what this
    reader reads.
    """
    from . import preprocess

    hop_samples = int(round(shape.HOP_SECONDS * preprocess.SAMPLE_RATE))
    if hop_samples < 1:
        raise ValueError(f"hop of {shape.HOP_SECONDS}s is shorter than a sample")
    length = int(frames) * hop_samples
    if length < 1:
        raise ValueError(f"a {frames}-frame window is empty")

    signal = np.asarray(pcm, dtype=np.float32)
    if signal.shape[0] == 0:
        raise ValueError("PCM file has no samples")

    if signal.shape[0] >= length:
        if signal.shape[0] == length:
            start = 0
        elif rng is None:
            start = (signal.shape[0] - length) // 2
        else:
            start = int(rng.integers(0, signal.shape[0] - length + 1))
        signal = signal[start : start + length]
    else:
        signal = np.pad(signal, (0, length - signal.shape[0]))

    if augmenter is not None:
        signal, _ = augmenter.apply(signal)

    mel = preprocess.log_mel(signal, sample_rate=preprocess.SAMPLE_RATE, n_mels=n_mels)
    window, _ = fit_window(mel, frames, rng)
    return window, frames


def fit_window(
    array: np.ndarray, frames: int, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, int]:
    """Cut or pad one utterance to exactly ``frames`` frames.

    Returns the window and how many of its frames are real audio.  Padding
    repeats the utterance's quietest frame instead of writing zeros: log-mel is
    not zero-centred, so a zero pad reads to the network as a loud broadband
    burst exactly where it has to learn that the speech stopped.
    """
    length = int(array.shape[0])
    if length == 0:
        raise ValueError("feature file has no frames")

    if length >= frames:
        if length == frames:
            start = 0
        elif rng is None:
            start = (length - frames) // 2
        else:
            start = int(rng.integers(0, length - frames + 1))
        window = array[start : start + frames]
        return np.ascontiguousarray(window, dtype=np.float32), frames

    quietest = array[int(np.argmin(array.mean(axis=1)))]
    padding = np.tile(quietest, (frames - length, 1))
    window = np.concatenate([array, padding], axis=0)
    return np.ascontiguousarray(window, dtype=np.float32), length


def collate(
    examples: list[Example],
    window,
    n_mels: int = 40,
    rng: np.random.Generator | None = None,
    augmenter=None,
) -> dict:
    """Turn a list of examples into one fixed-shape batch.

    ``augmenter`` applies to PCM rows only; see the module docstring for why a
    cached log-mel is left alone.
    """
    features: list[np.ndarray] = []
    input_frames: list[int] = []
    targets: list[list[int]] = []
    transcripts: list[str] = []
    ids: list[str] = []

    for example in examples:
        if example.kind == "pcm":
            stacked, valid = pcm_window(
                load_pcm(example.media), window.frames, rng, n_mels, augmenter
            )
        else:
            array = load_features(example.media, n_mels)
            stacked, valid = fit_window(array, window.frames, rng)
        features.append(stacked)
        input_frames.append(valid)
        targets.append(text.encode(example.text))
        transcripts.append(example.text)
        ids.append(example.id)

    return {
        "features": np.stack(features),
        "input_frames": input_frames,
        "targets": targets,
        "texts": transcripts,
        "ids": ids,
    }


def batches(
    examples: list[Example],
    batch_size: int,
    window,
    n_mels: int = 40,
    rng: np.random.Generator | None = None,
    shuffle: bool = True,
    augmenter=None,
):
    """Yield batches over ``examples`` for one epoch."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    order = list(range(len(examples)))
    if shuffle:
        if rng is not None:
            rng.shuffle(order)
        else:
            np.random.shuffle(order)

    for start in range(0, len(order), batch_size):
        chunk = [examples[index] for index in order[start : start + batch_size]]
        yield collate(chunk, window, n_mels=n_mels, rng=rng, augmenter=augmenter)
