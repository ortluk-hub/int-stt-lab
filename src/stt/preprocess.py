"""Common Voice TSV in, cached log-mel features and a manifest out.

This is the offline half of the contract ``stt.data`` describes: one run decodes
the corpus once, writes ``manifest.jsonl`` plus one ``.npy`` per utterance, and
the trainer then reads fixed windows from that cache every epoch.

Why the window decides the filter
---------------------------------
Common Voice recipes habitually keep clips between one and fifteen seconds.  This
model's input is a fixed 5.0 s window (``stt.shape``) and the trainer crops that
window at a random offset.  A twelve-second clip kept whole would be trained on
five seconds of audio while its transcript still describes twelve, so CTC would
be asked to align twelve seconds of text to 125 frames.  Nothing can be learned
from that pairing except noise, so clips longer than the window are dropped here
rather than cropped later.  Doing better means splitting them at silence, which
needs a forced aligner and is its own piece of work.

The front-end is plain numpy on purpose: it is the same arithmetic the on-device
extractor has to reproduce, and a dependency on a library means the training
cache and the phone disagree about pre-emphasis, windowing or mel scaling in some
invisible way.  ``SAMPLE_RATE``, ``N_MELS``, ``WIN_SECONDS`` and ``HOP_SECONDS``
are therefore constants, not options that a caller can quietly change.  Audio that
arrives at another rate is band-limited before it is decimated (see
``resample``): a 48 kHz phone recording carries 17-24 kHz content that would
otherwise fold straight into the band the model listens to.

Features are cached as float16.  Log-mel dynamic range is a few tens of dBs, so
float16 carries far more precision than the int8 graph that consumes it needs,
and the cache is 24 GB instead of 48 GB for three thousand hours.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import data, shape, text

SAMPLE_RATE = 32000
N_MELS = 40
WIN_SECONDS = 0.025
HOP_SECONDS = shape.HOP_SECONDS
N_FFT = 1024
FMIN_HZ = 20.0
LOG_FLOOR = 1e-10
CACHE_DTYPE = np.float16

# CTC needs at least one frame per target symbol, and greedy decoding of doubled
# letters needs a blank between them, so a transcript that fills the window is
# already unusable.  A 5 s window gives 125 steps; 96 leaves the headroom.
MAX_CHARS = 96


@dataclass(frozen=True)
class Clip:
    """One utterance from the Common Voice metadata."""

    id: str
    speaker: str
    sentence: str
    audio: pathlib.Path
    up_votes: int = 0
    down_votes: int = 0
    seconds: float | None = None


# -- metadata ---------------------------------------------------------------


def read_tsv(path: str | pathlib.Path) -> list[dict[str, str]]:
    """Read a Common Voice ``.tsv`` as rows of strings."""
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"{path} contains no rows")
    missing = {"client_id", "path", "sentence"} - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing column(s) {sorted(missing)}")
    return rows


def read_durations(path: str | pathlib.Path) -> dict[str, float]:
    """``clip_durations.tsv`` (clip name -> seconds), from the milliseconds column.

    Worth passing: it rejects clips the window cannot hold before they are
    decoded, which on a full corpus is most of the run time.
    """
    durations: dict[str, float] = {}
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = list(reader.fieldnames or [])
        duration_column = next((name for name in columns if name.startswith("duration")), None)
        if "clip" not in columns or duration_column is None:
            raise ValueError(
                f"{path}: expected 'clip' and 'duration[ms]' columns, got {columns}"
            )
        for row in reader:
            durations[pathlib.Path(row["clip"]).stem] = float(row[duration_column]) / 1000.0
    return durations


def load_clips(
    tsv_path: str | pathlib.Path,
    clips_dir: str | pathlib.Path,
    durations: dict[str, float] | None = None,
) -> list[Clip]:
    """Join the metadata rows with their audio paths."""
    clips: list[Clip] = []
    seen: set[str] = set()
    for row in read_tsv(tsv_path):
        audio = pathlib.Path(clips_dir) / row["path"]
        clip_id = audio.stem
        if clip_id in seen:
            continue
        seen.add(clip_id)
        clips.append(
            Clip(
                id=clip_id,
                speaker=row["client_id"],
                sentence=row["sentence"],
                audio=audio,
                up_votes=int(row.get("up_votes") or 0),
                down_votes=int(row.get("down_votes") or 0),
                seconds=None if durations is None else durations.get(clip_id),
            )
        )
    return clips


def select_clips(
    clips: list[Clip],
    *,
    min_up_votes: int = 2,
    max_down_votes: int = 0,
    min_seconds: float = 0.5,
    max_seconds: float | None = None,
    targets: str = "spoken",
    max_chars: int = MAX_CHARS,
) -> tuple[list[Clip], Counter]:
    """Drop clips the training window or the frozen vocabulary cannot express.

    A clip with no duration yet (no ``clip_durations.tsv``) survives this and is
    checked against the measured duration when it is decoded.
    """
    limit = shape.DEFAULT_FRAMES * HOP_SECONDS if max_seconds is None else max_seconds
    kept: list[Clip] = []
    dropped: Counter = Counter()

    for clip in clips:
        if clip.up_votes < min_up_votes:
            dropped["few_up_votes"] += 1
            continue
        if clip.down_votes > max_down_votes:
            dropped["down_voted"] += 1
            continue
        if clip.seconds is not None:
            if clip.seconds < min_seconds:
                dropped["too_short"] += 1
                continue
            if clip.seconds > limit:
                dropped["longer_than_window"] += 1
                continue
        normalised = text.normalise(clip.sentence, targets).text
        if not normalised:
            dropped["no_vocabulary_characters"] += 1
            continue
        if len(normalised) > max_chars:
            dropped["transcript_too_long"] += 1
            continue
        kept.append(clip)
    return kept, dropped


# -- audio and front-end ----------------------------------------------------


def read_audio(path: str | pathlib.Path) -> tuple[np.ndarray, int]:
    """Decode one file to mono float32 at its native rate."""
    try:
        import soundfile
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the cache writer needs soundfile to decode the corpus: "
            "pip install soundfile (wheels bundle libsndfile with MP3 support)"
        ) from error

    audio, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    return np.ascontiguousarray(mono, dtype=np.float32), int(rate)


# Anti-alias filter for audio decoded at a rate other than SAMPLE_RATE.  129 taps
# of Hamming-windowed sinc gives a ~55 dB stopband over a transition band of
# about 1.2 kHz at 48 kHz, which is what keeps a 48 kHz phone recording from
# folding its 17-24 kHz content back into the band the model listens to.  The
# passband ends at 0.9 of the lower Nyquist: the top few per cent of the band are
# rolled off rather than folded.
RESAMPLE_TAPS = 129
RESAMPLE_ROLLOFF = 0.9


def _anti_alias_kernel(
    source_rate: int, bandwidth_hz: float, taps: int = RESAMPLE_TAPS
) -> np.ndarray:
    """Hamming-windowed sinc lowpass below ``bandwidth_hz``, unit gain at DC."""
    if taps % 2 == 0:
        raise ValueError(f"taps must be odd so the kernel is symmetric, got {taps}")
    cutoff = RESAMPLE_ROLLOFF * bandwidth_hz
    normalized = 2.0 * cutoff / source_rate
    offsets = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
    kernel = normalized * np.sinc(normalized * offsets) * np.hamming(taps)
    return (kernel / kernel.sum()).astype(np.float32)


def _band_limit(audio: np.ndarray, source_rate: int, bandwidth_hz: float) -> np.ndarray:
    """Zero-phase FIR lowpass, edge-padded so the clip does not fade in or out."""
    kernel = _anti_alias_kernel(source_rate, bandwidth_hz)
    pad = (kernel.size - 1) // 2
    padded = np.pad(audio, (pad, pad), mode="edge")
    filtered = np.convolve(padded, kernel, mode="same")
    return filtered[pad : pad + audio.shape[0]].astype(np.float32)


def resample(audio: np.ndarray, source_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited resample to ``target_rate``.

    Decimation is the case that matters and the case a straight interpolation
    gets wrong: a 48 kHz recording carries content up to 24 kHz, and sampling it
    every third sample folds 17-24 kHz onto 8-11.5 kHz at full amplitude --
    silently, well inside the band this model listens to.  So the signal is
    lowpassed below the lower Nyquist first, which costs the top few per cent of
    the band and buys a stopband that does not leak.

    Upsampling cannot alias, but it runs the same filter: the images left by
    linear interpolation are a mirror of content near the source Nyquist, so
    rolling off that edge is what keeps them out of the band.

    This is the one place the cached features are not bit-exact with the
    on-device extractor, because the device is handed 32 kHz PCM and never needs
    to resample at all.
    """
    if source_rate == target_rate:
        return audio
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError(f"sample rates must be positive, got {source_rate} -> {target_rate}")

    signal = np.asarray(audio, dtype=np.float32)
    if signal.shape[0] == 0:
        return signal
    signal = _band_limit(signal, source_rate, min(source_rate, target_rate) / 2.0)

    duration = signal.shape[0] / float(source_rate)
    source_times = np.arange(signal.shape[0], dtype=np.float64) / source_rate
    target_times = np.arange(int(round(duration * target_rate)), dtype=np.float64) / target_rate
    return np.interp(target_times, source_times, signal).astype(np.float32)


def mel_filterbank(
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    sample_rate: int = SAMPLE_RATE,
    fmin: float = FMIN_HZ,
    fmax: float | None = None,
) -> np.ndarray:
    """Triangular HTK-mel filters, ``[n_mels, n_fft // 2 + 1]``.

    HTK mel with no area normalisation, i.e. what ``librosa.feature.melspectrogram``
    gives with its default ``htk=True, norm=None``: the on-device extractor has to
    produce the same bank, and every deviation is a train/deploy mismatch that
    looks like model error.
    """
    fmax = sample_rate / 2.0 if fmax is None else fmax
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)

    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)

    filters = np.zeros((n_mels, bins.size), dtype=np.float32)
    for index in range(n_mels):
        left, centre, right = edges[index], edges[index + 1], edges[index + 2]
        rising = (bins - left) / max(centre - left, 1e-9)
        falling = (right - bins) / max(right - centre, 1e-9)
        filters[index] = np.clip(np.minimum(rising, falling), 0.0, None)
    return filters


def log_mel(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
) -> np.ndarray:
    """Natural-log mel spectrogram, ``[frames, n_mels]`` float32.

    One frame per ``HOP_SECONDS`` with the window centred on it, which is what
    makes ``stt.shape``'s frame counts mean what they say: a 5.0 s clip is 501
    frames, and the trainer keeps 500 of them.
    """
    signal = resample(np.asarray(audio, dtype=np.float32), sample_rate)
    win_length = int(round(WIN_SECONDS * SAMPLE_RATE))
    hop_length = int(round(HOP_SECONDS * SAMPLE_RATE))
    if win_length < 1 or hop_length < 1:
        raise ValueError("window and hop must be at least one sample")
    if signal.shape[0] < win_length:
        signal = np.pad(signal, (0, win_length - signal.shape[0]))

    pad = win_length // 2
    padded = np.pad(signal, (pad, pad), mode="reflect" if signal.shape[0] > pad else "edge")
    frames = np.lib.stride_tricks.sliding_window_view(padded, win_length)[::hop_length]
    windowed = frames * np.hanning(win_length).astype(np.float32)

    power = np.abs(np.fft.rfft(windowed, n=n_fft, axis=-1)) ** 2
    mel = power @ mel_filterbank(n_mels, n_fft, SAMPLE_RATE).T
    return np.log(np.maximum(mel, LOG_FLOOR)).astype(np.float32)


# -- writing the cache ------------------------------------------------------


def _cache_clip(job: tuple) -> dict:
    """Decode, filter on measured duration and cache one clip.  Runs in a worker."""
    clip, features_dir, n_mels, min_seconds, max_seconds, targets = job
    audio, rate = read_audio(clip.audio)
    seconds = audio.shape[0] / float(rate)
    if seconds < min_seconds:
        return {"drop": "too_short", "id": clip.id}
    if seconds > max_seconds:
        return {"drop": "longer_than_window", "id": clip.id}

    mel = log_mel(audio, sample_rate=rate, n_mels=n_mels)
    if mel.shape[0] < 1:
        return {"drop": "no_frames", "id": clip.id}

    np.save(features_dir / f"{clip.id}.npy", mel.astype(CACHE_DTYPE))
    return {
        "id": clip.id,
        "rate": rate,
        "speaker": clip.speaker,
        "text": text.normalise(clip.sentence, targets).text,
        "features": (pathlib.Path("features") / f"{clip.id}.npy").as_posix(),
        "seconds": round(seconds, 3),
        "raw_text": clip.sentence,
    }


def _cache_all(jobs: list[tuple], workers: int):
    if workers <= 1:
        for job in jobs:
            yield _cache_clip(job)
        return

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(_cache_clip, jobs, chunksize=8)


def write_cache(
    clips: list[Clip],
    out_dir: str | pathlib.Path,
    *,
    n_mels: int = N_MELS,
    min_seconds: float = 0.5,
    max_seconds: float | None = None,
    targets: str = "spoken",
    workers: int = 1,
    val_fraction: float = 0.02,
    seed: int = 0,
    dropped: Counter | None = None,
    progress_every: int = 500,
) -> dict:
    """Cache ``clips`` under ``out_dir`` and write the manifest and a summary."""
    out = pathlib.Path(out_dir)
    features_dir = out / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    limit = shape.DEFAULT_FRAMES * HOP_SECONDS if max_seconds is None else max_seconds
    jobs = [
        (clip, features_dir, n_mels, min_seconds, limit, targets) for clip in clips
    ]

    rows: list[dict] = []
    counts: Counter = Counter(dropped or ())
    # The rates the corpus was actually decoded at.  A corpus that arrived above
    # SAMPLE_RATE went through the anti-alias filter; one below it was upsampled,
    # and its top mel bands are silence, so the number is worth writing down.
    rates: Counter = Counter()
    for index, result in enumerate(_cache_all(jobs, max(workers, 1)), 1):
        if "drop" in result:
            counts[result["drop"]] += 1
        else:
            rates[result.pop("rate")] += 1
            rows.append(result)
        if progress_every and index % progress_every == 0:
            print(f"{index}/{len(jobs)} clips, {len(rows)} cached", flush=True)

    if not rows:
        raise ValueError(
            f"no clip survived filtering ({dict(counts)}); there is nothing to train on"
        )

    rows.sort(key=lambda row: row["id"])
    manifest = out / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    examples = data.read_manifest(manifest)
    try:
        split = data.split_examples(examples, val_fraction=val_fraction, seed=seed, by="speaker")
    except ValueError as error:
        raise ValueError(
            f"this cache cannot be split speaker-disjoint ({error}). Pretraining needs "
            "a held-out voice; a clip-level split would report a validation number "
            "that is mostly memorisation of the voices it trained on."
        ) from error
    overlap = {example.speaker for example in split["train"]} & {
        example.speaker for example in split["val"]
    }
    if overlap:
        raise AssertionError(f"speaker split shares voices: {sorted(overlap)}")

    summary = {
        "tsv_rows": len(clips),
        "kept": len(rows),
        "dropped": dict(sorted(counts.items())),
        "hours": round(sum(row["seconds"] for row in rows) / 3600.0, 3),
        "speakers": len({row["speaker"] for row in rows}),
        "sample_rate": SAMPLE_RATE,
        "source_rates": {str(rate): count for rate, count in sorted(rates.items())},
        "n_mels": n_mels,
        "win_seconds": WIN_SECONDS,
        "hop_seconds": HOP_SECONDS,
        "feature_dtype": np.dtype(CACHE_DTYPE).name,
        "window_seconds": shape.DEFAULT_FRAMES * HOP_SECONDS,
        "val_fraction": val_fraction,
        "split": {"train": len(split["train"]), "val": len(split["val"]), "by": "speaker"},
        "manifest": str(manifest),
    }
    (out / "cache_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cache Common Voice log-mels for pretraining.")
    parser.add_argument("--tsv", required=True, help="validated.tsv (or train.tsv/dev.tsv)")
    parser.add_argument("--clips-dir", required=True, help="folder the 'path' column is relative to")
    parser.add_argument("--out", required=True, help="cache directory to write")
    parser.add_argument(
        "--durations",
        default=None,
        help="clip_durations.tsv; lets clips the window cannot hold be rejected before decoding",
    )
    parser.add_argument("--workers", type=int, default=1, help="decode processes")
    parser.add_argument("--val-fraction", type=float, default=0.02, help="speaker-disjoint val share")
    parser.add_argument("--min-seconds", type=float, default=0.5)
    parser.add_argument(
        "--max-seconds", type=float, default=None, help="defaults to the 5.0 s training window"
    )
    parser.add_argument("--min-up-votes", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS)
    parser.add_argument("--limit", type=int, default=None, help="cache at most N clips")
    arguments = parser.parse_args(argv)

    durations = read_durations(arguments.durations) if arguments.durations else None
    clips = load_clips(arguments.tsv, arguments.clips_dir, durations)
    kept, dropped = select_clips(
        clips,
        min_up_votes=arguments.min_up_votes,
        min_seconds=arguments.min_seconds,
        max_seconds=arguments.max_seconds,
        max_chars=arguments.max_chars,
    )
    print(f"{len(kept)} of {len(clips)} clips pass the metadata filter ({dict(dropped)})", flush=True)
    if arguments.limit is not None:
        kept = kept[: arguments.limit]
    if not kept:
        raise SystemExit("nothing to cache: every clip was filtered out")

    summary = write_cache(
        kept,
        arguments.out,
        min_seconds=arguments.min_seconds,
        max_seconds=arguments.max_seconds,
        workers=arguments.workers,
        val_fraction=arguments.val_fraction,
        dropped=dropped,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
