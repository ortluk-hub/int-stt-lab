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
3. Write the samples as float16 and one manifest row per clip.

What it does not do is augment.  Noise and reverb are mixed onto each training
window by ``stt.augment.Augmenter``, once per epoch, so a clip seen fifteen times
is fifteen variants.  Two reasons it moved there: a variant baked into the cache
is the only variant the model ever sees, and a cache that carries reverb would be
convolved a second time the moment the loop mixes its own.  So what lands on disk
is the dry signal, and ``pcm_summary.json`` says so instead of leaving the reader
to guess whether the numbers describe an augmented corpus.

The same argument applies to the noise beds and RIRs: they are loaded by the
trainer, from the ``augment`` block of the stage config, and this writer never
opens them.  Re-running it is therefore free of any augmenter state, and two runs
with the same seed give the same bytes.

Level is relative, not absolute
-------------------------------
Nothing here normalises the corpus to a common level.  That is deliberate: the
device's front-end decides absolute level, and level-normalising here would hide a
real recording problem (a phone that clipped, or an AGC that pumped) behind a tidy
cache.  If the recordings come in at wildly different levels, that is worth seeing
in the summary first.

Size
----
Float16 PCM at 32 kHz is 64 kB per second, so 230 MB per hour of fine-tune audio.
That is affordable for an hour or two of the user's own recordings and would not
be for the pretrain corpus, which is why only this stage caches PCM.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter

import numpy as np

from . import data, preprocess, shape, text

SAMPLE_RATE = preprocess.SAMPLE_RATE
CACHE_DTYPE = np.float16


def _cache_clip(
    clip: preprocess.Clip,
    pcm_dir: pathlib.Path,
    min_seconds: float,
    max_seconds: float,
    targets: str,
) -> dict:
    """Decode, filter and cache one clip as dry PCM."""
    audio, rate = preprocess.read_audio(clip.audio)
    seconds = audio.shape[0] / float(rate)
    if seconds < min_seconds:
        return {"drop": "too_short", "id": clip.id}
    if seconds > max_seconds:
        return {"drop": "longer_than_window", "id": clip.id}

    speech = preprocess.resample(audio, rate)
    if speech.shape[0] == 0:
        return {"drop": "no_samples", "id": clip.id}

    np.save(pcm_dir / f"{clip.id}.npy", speech.astype(CACHE_DTYPE))

    return {
        "id": clip.id,
        "speaker": clip.speaker,
        "text": text.normalise(clip.sentence, targets).text,
        "kind": "pcm",
        "media": (pathlib.Path("pcm") / f"{clip.id}.npy").as_posix(),
        "seconds": round(speech.shape[0] / SAMPLE_RATE, 3),
        "source_rate": rate,
        "raw_text": clip.sentence,
    }


def write_cache(
    clips: list[preprocess.Clip],
    out_dir: str | pathlib.Path,
    *,
    min_seconds: float = 0.5,
    max_seconds: float | None = None,
    targets: str = "spoken",
    val_fraction: float = 0.1,
    seed: int = 0,
    dropped: Counter | None = None,
    progress_every: int = 500,
) -> dict:
    """Cache ``clips`` as dry PCM under ``out_dir``; write manifest + summary."""
    out = pathlib.Path(out_dir)
    pcm_dir = out / "pcm"
    pcm_dir.mkdir(parents=True, exist_ok=True)

    limit = shape.DEFAULT_FRAMES * preprocess.HOP_SECONDS if max_seconds is None else max_seconds
    counts: Counter = Counter(dropped or ())
    rates: Counter = Counter()
    rows: list[dict] = []

    for index, clip in enumerate(clips, 1):
        result = _cache_clip(clip, pcm_dir, min_seconds, limit, targets)
        if "drop" in result:
            counts[result["drop"]] += 1
        else:
            rates[result.pop("source_rate")] += 1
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
            "applied": "train-time",
            "comment": (
                "Dry PCM on purpose: stt.train mixes noise and reverb onto each "
                "window once per epoch, so one clip is many variants. Baking a "
                "variant in here would fix it for every epoch and convolve the "
                "reverb twice."
            ),
        },
        "val_fraction": val_fraction,
        "split": {"train": len(split["train"]), "val": len(split["val"]), "by": "clip"},
        "manifest": str(manifest),
    }
    (out / "pcm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cache fine-tune PCM for training-time waveform augmentation."
    )
    parser.add_argument("--tsv", required=True, help="metadata TSV (path, sentence, client_id)")
    parser.add_argument("--clips-dir", required=True, help="folder the 'path' column is relative to")
    parser.add_argument("--out", required=True, help="cache directory to write")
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
    parser.add_argument("--seed", type=int, default=0, help="split seed")
    arguments = parser.parse_args(argv)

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
