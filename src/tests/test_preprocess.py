"""The offline cache writer: front-end arithmetic, filtering and the manifest.

The last test is the one that matters: it writes a corpus through the writer and
loads it back through ``stt.data``, so a change to either side of the manifest
contract fails here rather than on a three-hour decode.

Run either with pytest or directly: ``python src/tests/test_preprocess.py``.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from stt import data, preprocess, shape, text

TEXTS = ["play music", "next track", "one oh five main street", "pause"]

COLUMNS = ["client_id", "path", "sentence", "up_votes", "down_votes"]


def _write_wav(path: pathlib.Path, seconds: float, rate: int = 32000, frequency: float = 440.0) -> None:
    import soundfile

    times = np.arange(int(round(seconds * rate)), dtype=np.float32) / rate
    audio = 0.2 * np.sin(2.0 * np.pi * frequency * times)
    soundfile.write(str(path), audio.astype(np.float32), rate)


def _write_tsv(path: pathlib.Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            handle.write("\t".join(str(row[column]) for column in COLUMNS) + "\n")


def _clip(clip_id: str, speaker: str, sentence: str, seconds: float, **votes) -> preprocess.Clip:
    return preprocess.Clip(
        id=clip_id,
        speaker=speaker,
        sentence=sentence,
        audio=pathlib.Path(f"{clip_id}.mp3"),
        up_votes=votes.get("up_votes", 3),
        down_votes=votes.get("down_votes", 0),
        seconds=seconds,
    )


def _corpus(root: pathlib.Path, speakers: int, rows: int, seconds=(0.6, 0.9, 1.2)):
    clips_dir = root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    tsv_rows: list[dict] = []
    for index in range(rows):
        name = f"clip_{index}.wav"
        _write_wav(clips_dir / name, seconds=seconds[index % len(seconds)])
        tsv_rows.append(
            {
                "client_id": f"speaker-{index % speakers}",
                "path": name,
                "sentence": TEXTS[index % len(TEXTS)],
                "up_votes": 3,
                "down_votes": 0,
            }
        )
    tsv = root / "validated.tsv"
    _write_tsv(tsv, tsv_rows)
    return tsv, clips_dir


def test_log_mel_makes_one_frame_per_hop() -> None:
    """The frame count is what makes shape.HOP_SECONDS a promise, not a comment."""
    mel = preprocess.log_mel(np.zeros(32000, dtype=np.float32))
    assert mel.shape == (101, preprocess.N_MELS), mel.shape
    assert np.isfinite(mel).all()
    assert mel.dtype == np.float32


def test_log_mel_puts_a_tone_in_the_band_it_belongs_to() -> None:
    times = np.arange(32000, dtype=np.float32) / 32000
    for frequency in (440.0, 4000.0):
        audio = 0.5 * np.sin(2.0 * np.pi * frequency * times)
        low = preprocess.log_mel(audio).mean(axis=0).argmax()
        if frequency == 440.0:
            low_band = int(low)
        else:
            high_band = int(low)
    assert low_band < high_band, (low_band, high_band)
    assert low_band < preprocess.N_MELS // 2


def _tone(audio: np.ndarray, rate: int, frequency: float) -> float:
    """Amplitude of ``frequency`` in ``audio``, measured with a Hann-windowed fit."""
    times = np.arange(audio.shape[0], dtype=np.float64) / rate
    window = np.hanning(audio.shape[0])
    return float(abs(np.sum(audio * window * np.exp(-2j * np.pi * frequency * times))) * 2.0 / window.sum())


def test_resample_removes_what_would_alias() -> None:
    """20 kHz at 48 kHz folds onto 12 kHz if the decimation does not filter first."""
    source_rate = 48000
    times = np.arange(source_rate, dtype=np.float64) / source_rate
    audio = np.sin(2.0 * np.pi * 20000.0 * times).astype(np.float32)

    # What the writer used to do: sample straight onto the 32 kHz grid.  Without
    # this the test proves nothing, because a tone that does not fold would be
    # absent either way.
    straight = np.interp(np.arange(32000, dtype=np.float64) / 32000, times, audio)
    # 0.63 rather than 1.0: interpolation is itself a triangular lowpass, and the
    # 20 kHz tone sits near Nyquist.  Still plainly an audible alias.
    folded = _tone(straight.astype(np.float32), 32000, 12000.0)
    assert folded > 0.5, folded

    out = preprocess.resample(audio, source_rate)

    assert out.shape == (32000,), out.shape
    leaked = _tone(out, 32000, 12000.0)
    assert leaked < 1e-3, leaked


def test_resample_keeps_the_band_it_keeps() -> None:
    """Band-limiting must not cost the speech band."""
    for source_rate in (44100, 48000):
        times = np.arange(source_rate, dtype=np.float64) / source_rate
        audio = np.sin(2.0 * np.pi * 1000.0 * times).astype(np.float32)
        out = preprocess.resample(audio, source_rate)
        amplitude = _tone(out, preprocess.SAMPLE_RATE, 1000.0)
        assert 0.97 < amplitude < 1.03, (source_rate, amplitude)


def test_resample_preserves_duration_and_level() -> None:
    audio = np.full(44100, 0.5, dtype=np.float32)
    out = preprocess.resample(audio, 44100)
    assert out.shape == (32000,), out.shape
    # The edge padding is what stops the filter fading the clip in and out.
    assert abs(float(out.mean()) - 0.5) < 1e-3, out.mean()
    assert abs(float(out[:64].mean()) - 0.5) < 1e-3, out[:64].mean()


def test_resample_leaves_the_device_rate_alone() -> None:
    audio = np.arange(3200, dtype=np.float32)
    assert preprocess.resample(audio, preprocess.SAMPLE_RATE) is audio
    for rate in (0, -32000):
        try:
            preprocess.resample(audio, rate)
        except ValueError as error:
            assert "sample rates" in str(error), error
        else:
            raise AssertionError(f"resample accepted a source rate of {rate}")


def test_log_mel_hears_the_tone_but_not_its_alias() -> None:
    """The alias has to be gone before the mel front-end can ever see it."""
    rate = 48000
    times = np.arange(rate, dtype=np.float64) / rate
    alias = np.sin(2.0 * np.pi * 20000.0 * times).astype(np.float32)
    real = preprocess.log_mel(np.sin(2.0 * np.pi * 12000.0 * times).astype(np.float32), rate)
    leaked = preprocess.log_mel(alias, rate)

    straight = np.interp(np.arange(32000, dtype=np.float64) / 32000, times, alias)
    folded = preprocess.log_mel(straight.astype(np.float32), preprocess.SAMPLE_RATE)
    assert abs(float(folded.max()) - float(real.max())) < 1.0, (folded.max(), real.max())

    # log-mel is a natural log, so 8 nats is about 35 dB of energy.  The filter's
    # stopband is 69 dB; the rest of the gap is how much of a mel band a pure
    # tone actually fills.
    assert float(folded.max()) - float(leaked.max()) > 8.0, (folded.max(), leaked.max())


def test_selection_drops_what_the_window_cannot_hold() -> None:
    clips = [
        _clip("keep", "spk1", "play music", 3.0),
        _clip("too_long", "spk2", "a much longer sentence", 7.0),
        _clip("too_short", "spk3", "play", 0.2),
        _clip("downvoted", "spk4", "next track", 2.0, down_votes=1),
        _clip("unvoted", "spk5", "next track", 2.0, up_votes=1),
        _clip("unpronounceable", "spk6", "\u266a\u266a\u266a", 2.0),
    ]
    kept, dropped = preprocess.select_clips(clips)

    assert [clip.id for clip in kept] == ["keep"], kept
    assert dropped["longer_than_window"] == 1, dropped
    assert dropped["too_short"] == 1, dropped
    assert dropped["down_voted"] == 1, dropped
    assert dropped["few_up_votes"] == 1, dropped
    assert dropped["no_vocabulary_characters"] == 1, dropped


def test_transcript_longer_than_the_ctc_budget_is_rejected() -> None:
    """A transcript that fills the window leaves no room for blanks."""
    steps = shape.ctc_steps(shape.DEFAULT_FRAMES)
    clips = [_clip("long", "spk1", "a " * 80, 4.0)]
    kept, dropped = preprocess.select_clips(clips, max_chars=steps - 4)
    assert not kept and dropped["transcript_too_long"] == 1, dropped


def test_durations_tsv_is_read_as_seconds() -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "clip_durations.tsv"
        path.write_text(
            "clip\tduration[ms]\nclip_a.mp3\t1234\nclip_b.mp3\t2000\n", encoding="utf-8"
        )
        durations = preprocess.read_durations(path)
    assert durations == {"clip_a": 1.234, "clip_b": 2.0}, durations


def test_cache_writer_produces_a_manifest_the_trainer_can_load() -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        tsv, clips_dir = _corpus(root, speakers=4, rows=8)
        out = root / "cache"

        assert (
            preprocess.main(
                [
                    "--tsv",
                    str(tsv),
                    "--clips-dir",
                    str(clips_dir),
                    "--out",
                    str(out),
                    "--val-fraction",
                    "0.5",
                ]
            )
            == 0
        )

        summary = json.loads((out / "cache_summary.json").read_text(encoding="utf-8"))
        assert summary["kept"] == 8, summary
        assert summary["speakers"] == 4, summary
        assert summary["source_rates"] == {"32000": 8}, summary["source_rates"]
        assert summary["split"]["train"] and summary["split"]["val"], summary["split"]

        examples = data.read_manifest(out / "manifest.jsonl")
        assert len(examples) == 8, len(examples)
        assert all(example.text for example in examples)

        batch = data.collate(examples[:2], shape.Window(frames=64), n_mels=preprocess.N_MELS)
        assert batch["features"].shape == (2, 64, preprocess.N_MELS), batch["features"].shape
        assert all(target for target in batch["targets"])

        window, valid = data.fit_window(
            data.load_features(examples[0].features, preprocess.N_MELS),
            shape.DEFAULT_FRAMES,
        )
        assert window.shape == (shape.DEFAULT_FRAMES, preprocess.N_MELS), window.shape
        assert 0 < valid <= shape.DEFAULT_FRAMES, valid


def test_single_speaker_cache_is_refused() -> None:
    """Pretraining needs an unseen voice; the writer says so instead of shipping a lie."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        tsv, clips_dir = _corpus(root, speakers=1, rows=6)
        try:
            preprocess.main(
                ["--tsv", str(tsv), "--clips-dir", str(clips_dir), "--out", str(root / "cache")]
            )
        except ValueError as error:
            assert "speaker" in str(error), error
            return
    raise AssertionError("a one-speaker cache was written for pretraining")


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
