"""Fine-tune corpus TSV in, cached PCM and a manifest the trainer can read.

This is the second half of the caching contract ``stt.data`` describes.  The
pretrain cache (``stt.preprocess``) stores log-mel frames; this one stores PCM,
because the fine-tune augmentation is a convolution and an additive noise floor,
and neither has a meaning after the phase has been discarded and the magnitude
logged (see ``stt.augment``).

What it does to a clip
----------------------
1. Decode it to mono float32 at its native rate and band-limit it to 32 kHz --
   the same ``preprocess.resample`` the pretrain cache uses, because the user's
   car recordings arrive at 44.1 or 48 kHz and their 17-24 kHz content would
   otherwise fold into the band the model listens to.
2. Drop it if the fixed 5.0 s window cannot hold it.  This is the one filter that
   is not about metadata, and it is the same argument the pretrain cache makes: a
   twelve-second clip cropped to five seconds still carries a twelve-second
   transcript, and CTC cannot be asked to align that.  Splitting long clips at
   silence needs a forced aligner and is its own piece of work.
3. Apply the ``augment`` block from ``finetune.json`` on the waveform: reverb
   drawn from ``data/rir``, then noise from ``data/noise/car`` at an SNR drawn
   from ``augment.snr_db``.
4. Write the samples as float16 and one manifest row per clip.

One variant per clip, chosen deterministically from the seed and the clip id.  The
alternative -- re-drawing the reverb and SNR every epoch -- is more augmentation
for free, but it belongs in the training loop, not in a cache whose whole point is
that ``python -m stt.pcm_cache`` twice gives the same bytes twice.  The trade is
recorded in ``pcm_summary.json`` rather than left implicit.

Level is relative, not absolute
-------------------------------
Noise is mixed against each clip's own RMS, so nothing here normalises the corpus
to a common level.  That is deliberate: the device's front-end decides absolute
level, and level-normalising here would hide a real recording problem (a phone
that clipped, or an AGC that pumped) behind a tidy cache.  If the recordings come
in at wildly different levels, that is worth seeing in the summary first.

Size
----
Float16 PCM at 32 kHz is 64 kB per second, so 230 MB per hour of fine-tune audio.
That is affordable for an hour or two of the user's own recordings and would not
be for the pretrain corpus, which is why only this stage caches PCM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections import Counter

import numpy as np

from . import augment, data, preprocess, shape, text

SAMPLE_RATE = preprocess.SAMPLE_RATE
CACHE_DTYPE = np.float16


def _rng(seed: int, clip_id: str) -> np.random.Generator:
    """Per-clip generator: the same seed and id give the same augmentation.

    Seeding by position in the corpus would reshuffle the whole cache whenever the
    metadata file gained a row, which makes a re-run impossible to diff.
    """
    digest = hashlib.sha256(f"{seed}:{clip_id}".encode()).digest()
    return np.random.default_rng([int(seed), int.from_bytes(digest[:4], "big")])


def augment_config(config: dict) -> dict:
    """Pull and validate the ``augment`` block out of a stage config."""
    if not isinstance(config, dict):
        raise ValueError("the config must be a JSON object")
    return augment.validate(config.get("augment", {}))


def _cache_clip(
    clip: preprocess.Clip,
    pcm_dir: pathlib.Path,
    cfg: dict,
    beds: list[tuple[str, np.ndarray]],
    rirs: list[tuple[str, np.ndarray]],
    seed: int,
    min_seconds: float,
    max_seconds: float,
    targets: str,
) -> dict:
    """Decode, augment and cache one clip."""
    audio, rate = preprocess.read_audio(clip.audio)
    seconds = audio.shape[0] / float(rate)
    if seconds < min_seconds:
        return {"drop": "too_short", "id": clip.id}
    if seconds > max_seconds:
        return {"drop": "longer_than_window", "id": clip.id}

    speech = preprocess.resample(audio, rate)
    if speech.shape[0] == 0:
        return {"drop": "no_samples", "id": clip.id}

    samples, record = augment.augment(speech, cfg, beds, rirs, _rng(seed, clip.id))
    np.save(pcm_dir / f"{clip.id}.npy", samples.astype(CACHE_DTYPE))

    return {
        "id": clip.id,
        "speaker": clip.speaker,
        "text": text.normalise(clip.sentence, targets).text,
        "kind": "pcm",
        "media": (pathlib.Path("pcm") / f"{clip.id}.npy").as_posix(),
        "seconds": round(samples.shape[0] / SAMPLE_RATE, 3),
        "source_rate": rate,
        "raw_text": clip.sentence,
        "augmentation": record,
    }


def write_cache(
    clips: list[preprocess.Clip],
    out_dir: str | pathlib.Path,
    config: dict,
    *,
    noise_dir: str | pathlib.Path | None = None,
    rir_dir: str | pathlib.Path | None = None,
    min_seconds: float = 0.5,
    max_seconds: float | None = None,
    targets: str = "spoken",
    val_fraction: float = 0.1,
    seed: int = 0,
    dropped: Counter | None = None,
    progress_every: int = 500,
) -> dict:
    """Cache ``clips`` as augmented PCM under ``out_dir``; write manifest + summary."""
    cfg = augment_config(config)
    out = pathlib.Path(out_dir)
    pcm_dir = out / "pcm"
    pcm_dir.mkdir(parents=True, exist_ok=True)

    beds: list[tuple[str, np.ndarray]] = []
    rirs: list[tuple[str, np.ndarray]] = []
    if cfg["p_noise"] > 0.0:
        source = noise_dir if noise_dir is not None else config["augment"].get("noise_beds")
        if not source:
            raise ValueError(
                "augment.p_noise is set but the config names no augment.noise_beds folder"
            )
        beds = augment.load_beds(source)
    if cfg["p_rir"] > 0.0:
        source = rir_dir if rir_dir is not None else config["augment"].get("rir")
        if not source:
            raise ValueError("augment.p_rir is set but the config names no augment.rir folder")
        rirs = augment.load_rirs(source)

    limit = shape.DEFAULT_FRAMES * preprocess.HOP_SECONDS if max_seconds is None else max_seconds
    counts: Counter = Counter(dropped or ())
    rates: Counter = Counter()
    rows: list[dict] = []
    noisy = 0
    reverberant = 0
    scaled = 0

    for index, clip in enumerate(clips, 1):
        result = _cache_clip(
            clip, pcm_dir, cfg, beds, rirs, seed, min_seconds, limit, targets
        )
        if "drop" in result:
            counts[result["drop"]] += 1
        else:
            rates[result.pop("source_rate")] += 1
            record = result["augmentation"]
            noisy += record["noise"] is not None
            reverberant += record["rir"] is not None
            scaled += record["scale"] < 1.0
            rows.append(result)
        if progress_every and index % progress_every == 0:
            print(f"{index}/{len(clips)} clips, {len(rows)} cached", flush=True)

    if not rows:
        raise ValueError(
            f"no clip survived filtering ({dict(counts)}); there is nothing to fine-tune on"
        )

    rows.sort(key=lambda row: row["id"])
    manifest = out / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    # The corpus is one person in one car, so a speaker split is impossible here and
    # the split is by clip.  ``data`` refuses nothing for that, ``train``'s summary
    # records it, and this summary repeats it so the optimism is visible from the
    # cache alone.
    examples = data.read_manifest(manifest)
    split = data.split_examples(examples, val_fraction=val_fraction, seed=seed, by="clip")
    overlap = {example.id for example in split["train"]} & {
        example.id for example in split["val"]
    }
    if overlap:
        raise AssertionError(f"clip split shares clips: {sorted(overlap)}")

    snrs = [row["augmentation"]["snr_db"] for row in rows if row["augmentation"]["snr_db"] is not None]
    summary = {
        "tsv_rows": len(clips),
        "kept": len(rows),
        "dropped": dict(sorted(counts.items())),
        "hours": round(sum(row["seconds"] for row in rows) / 3600.0, 3),
        "speakers": len({row["speaker"] for row in rows}),
        "sample_rate": SAMPLE_RATE,
        "source_rates": {str(rate): count for rate, count in sorted(rates.items())},
        "cache_dtype": np.dtype(CACHE_DTYPE).name,
        "window_seconds": shape.DEFAULT_FRAMES * preprocess.HOP_SECONDS,
        "augment": {
            "stage": cfg["stage"],
            "snr_db": cfg["snr_db"],
            "p_noise": cfg["p_noise"],
            "p_rir": cfg["p_rir"],
            "noise_beds": len(beds),
            "rirs": len(rirs),
            "augmented": {"noise": noisy, "rir": reverberant},
            "snr_applied": None
            if not snrs
            else [round(min(snrs), 3), round(max(snrs), 3)],
            # A clip that had to be turned down is a clip whose room plus noise was
            # louder than full scale; it is not an error, but it is why the peak of
            # the cleaned clip can be lower than augmentation would suggest.
            "scaled_for_headroom": scaled,
            "variants_per_clip": 1,
        },
        "val_fraction": val_fraction,
        "split": {"train": len(split["train"]), "val": len(split["val"]), "by": "clip"},
        "manifest": str(manifest),
    }
    (out / "pcm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cache fine-tune PCM with waveform noise and reverb augmentation."
    )
    parser.add_argument("--tsv", required=True, help="metadata TSV (path, sentence, client_id)")
    parser.add_argument("--clips-dir", required=True, help="folder the 'path' column is relative to")
    parser.add_argument("--out", required=True, help="cache directory to write")
    parser.add_argument(
        "--config", required=True, help="stage config whose augment block to apply, e.g. src/configs/finetune.json"
    )
    parser.add_argument("--noise-dir", default=None, help="override augment.noise_beds")
    parser.add_argument("--rir-dir", default=None, help="override augment.rir")
    parser.add_argument(
        "--durations",
        default=None,
        help="clip_durations.tsv; lets clips the window cannot hold be rejected before decoding",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1, help="clip-level val share")
    parser.add_argument("--min-seconds", type=float, default=0.5)
    parser.add_argument(
        "--max-seconds", type=float, default=None, help="defaults to the 5.0 s training window"
    )
    parser.add_argument("--min-up-votes", type=int, default=0, help="0 disables the vote filter")
    parser.add_argument("--max-chars", type=int, default=preprocess.MAX_CHARS)
    parser.add_argument("--limit", type=int, default=None, help="cache at most N clips")
    parser.add_argument("--seed", type=int, default=0, help="augmentation and split seed")
    arguments = parser.parse_args(argv)

    config = json.loads(pathlib.Path(arguments.config).read_text(encoding="utf-8"))
    durations = preprocess.read_durations(arguments.durations) if arguments.durations else None
    clips = preprocess.load_clips(arguments.tsv, arguments.clips_dir, durations)
    kept, dropped = preprocess.select_clips(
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
        config,
        noise_dir=arguments.noise_dir,
        rir_dir=arguments.rir_dir,
        min_seconds=arguments.min_seconds,
        max_seconds=arguments.max_seconds,
        val_fraction=arguments.val_fraction,
        seed=arguments.seed,
        dropped=dropped,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
