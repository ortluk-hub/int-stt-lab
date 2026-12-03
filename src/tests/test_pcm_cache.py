"""The fine-tune cache: dry PCM, the manifest, the window and the augmenter.

The end-to-end test is the load-bearing one.  It writes a corpus through the
writer, reads it back through ``stt.data`` and builds a training batch, so the
manifest contract and the PCM crop are checked together rather than in isolation
-- which is the failure that would otherwise appear an hour into a fine-tune.

The augmentation tests moved with the augmentation.  Noise and reverb are now
mixed onto each window inside the training loop, so what is worth checking is that
the cache stays dry, that two epochs of the same clip differ, and that a cached
log-mel (the replay corpus) is never touched by a waveform augmenter.

What these tests cannot show is whether the noise floors are *the right* noise
floors: that is a question about the recordings, not about the code.  They check
that the SNR asked for is the SNR applied, that the RIR changes the signal, and
that neither happens when the config says it should not.

Run either with pytest or directly: ``python src/tests/test_pcm_cache.py``.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from stt import augment, data, pcm_cache, preprocess, shape

SENTENCES = ["play music", "next track", "call mom", "one oh five main street"]

FRAMES = 100
HOP_SAMPLES = int(round(shape.HOP_SECONDS * preprocess.SAMPLE_RATE))


# -- fixtures ---------------------------------------------------------------


def _write_wav(path: pathlib.Path, samples: np.ndarray, rate: int = 32000) -> None:
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), np.asarray(samples, dtype=np.float32), rate)


def _tone(seconds: float, rate: int = 32000, frequency: float = 440.0, amplitude: float = 0.2):
    times = np.arange(int(round(seconds * rate)), dtype=np.float32) / rate
    return amplitude * np.sin(2.0 * np.pi * frequency * times)


def _noise_bed(seconds: float = 2.0, rate: int = 48000, seed: int = 3) -> np.ndarray:
    """Car-ish noise: broadband, coloured slightly low by a one-pole smoother."""
    generator = np.random.default_rng(seed)
    white = generator.standard_normal(int(round(seconds * rate)))
    smoothed = np.convolve(white, np.ones(8) / 8.0, mode="same")
    return (0.3 * smoothed / np.max(np.abs(smoothed))).astype(np.float32)


def _rir(seconds: float = 0.05, rate: int = 32000, seed: int = 5) -> np.ndarray:
    """A decaying noise burst: a room, in the smallest form that is still one."""
    generator = np.random.default_rng(seed)
    length = int(round(seconds * rate))
    decay = np.exp(-np.arange(length) / (0.15 * length))
    return (generator.standard_normal(length) * decay).astype(np.float32)


def _corpus(root: pathlib.Path, rows: int, seconds: float = 0.8, rate: int = 32000):
    clips_dir = root / "clips"
    rows_text: list[dict] = []
    for index in range(rows):
        name = f"clip_{index}.wav"
        _write_wav(clips_dir / name, _tone(seconds, rate, 440.0 + 40.0 * index), rate)
        rows_text.append(
            {
                "client_id": "driver",
                "path": name,
                "sentence": SENTENCES[index % len(SENTENCES)],
                "up_votes": 0,
                "down_votes": 0,
            }
        )
    tsv = root / "recordings.tsv"
    with tsv.open("w", encoding="utf-8", newline="") as handle:
        handle.write("client_id\tpath\tsentence\tup_votes\tdown_votes\n")
        for row in rows_text:
            handle.write("\t".join(str(row[key]) for key in row) + "\n")
    return tsv, clips_dir


def _config(root: pathlib.Path, *, p_noise: float = 1.0, p_rir: float = 1.0, **overrides) -> dict:
    block = {
        "noise_beds": str(root / "noise"),
        "rir": str(root / "rir"),
        "snr_db": [5, 20],
        "p_noise": p_noise,
        "p_rir": p_rir,
        "stage": "waveform",
    }
    block.update(overrides)
    return {"stage": "finetune", "augment": block}


def _augmenter(root: pathlib.Path, seed: int | list[int] = 0, **overrides) -> augment.Augmenter:
    return augment.Augmenter.from_config(_config(root, **overrides), seed=seed)


def _beds_and_rirs(root: pathlib.Path):
    noise_dir = root / "noise"
    rir_dir = root / "rir"
    _write_wav(noise_dir / "cabin_a.wav", _noise_bed(), rate=48000)
    _write_wav(noise_dir / "cabin_b.wav", _noise_bed(seed=11), rate=44100)
    _write_wav(rir_dir / "cabin_a.wav", _rir(), rate=32000)
    return noise_dir, rir_dir


def _cached(root: pathlib.Path, rows: int = 4):
    """A corpus on disk plus the examples the trainer would read."""
    tsv, clips_dir = _corpus(root, rows=rows)
    clips = preprocess.load_clips(tsv, clips_dir)
    pcm_cache.write_cache(clips, root / "cache")
    return clips, data.read_manifest(root / "cache" / "manifest.jsonl")


# -- the mixer --------------------------------------------------------------


def test_noise_mix_hits_the_requested_snr() -> None:
    """The SNR in the config has to be the SNR in the clip, measured in RMS."""
    speech = _tone(1.0, amplitude=0.1)
    bed = _noise_bed(seconds=1.5)
    for snr_db in (5.0, 12.5, 20.0):
        mixed = augment.mix_noise(speech, bed, snr_db, np.random.default_rng(0))
        noise = mixed - speech
        measured = 20.0 * np.log10(augment.rms(speech) / augment.rms(noise))
        assert abs(measured - snr_db) < 0.5, (snr_db, measured)


def test_noise_mix_keeps_the_clip_length_even_from_a_short_bed() -> None:
    speech = _tone(2.0)
    bed = _noise_bed(seconds=0.1)
    mixed = augment.mix_noise(speech, bed, 10.0, np.random.default_rng(1))
    assert mixed.shape == speech.shape, mixed.shape


def test_a_silent_bed_is_refused_rather_than_given_infinite_gain() -> None:
    speech = _tone(0.5)
    try:
        augment.mix_noise(speech, np.zeros(16000, dtype=np.float32), 10.0)
    except ValueError as error:
        assert "silent" in str(error), error
        return
    raise AssertionError("a silent noise bed was mixed at a finite gain")


# -- the reverb -------------------------------------------------------------


def test_rir_spreads_a_spike_past_itself() -> None:
    """Convolution is the point of the waveform path: the tail is new audio."""
    impulse = np.zeros(8000, dtype=np.float32)
    impulse[100] = 1.0

    # A single-tap RIR is the direct path and nothing else, so it must be a no-op
    # to within the FFT round-trip's rounding, which is ~1e-8.
    direct = augment.apply_rir(impulse, np.array([1.0], dtype=np.float32))
    assert np.allclose(direct, impulse, atol=1e-6), float(np.abs(direct - impulse).max())

    roomy = augment.apply_rir(impulse, _rir())
    assert roomy.shape == impulse.shape, roomy.shape
    assert not np.allclose(roomy, impulse), "the room did nothing"
    # Unit-energy normalisation, checked on the impulse response it produces: the
    # same total energy as the spike had, spread over the room's decay.
    assert abs(float(np.sum(roomy**2)) - 1.0) < 1e-3, float(np.sum(roomy**2))
    # ... spread, not merely delayed: there is energy well past the direct tap.
    assert float(np.max(np.abs(roomy[200:]))) > 1e-3, float(np.max(np.abs(roomy[200:])))


def test_rir_keeps_the_clip_level() -> None:
    """Energy normalisation: a room changes the timbre, not the volume.

    The same room measured 10x louder must produce the same samples, or the corpus
    would be augmented with the distance at which the sweep was recorded.
    """
    room = _rir()
    speech = _noise_bed(seconds=1.0, rate=32000)
    quiet = augment.apply_rir(speech, room)
    loud = augment.apply_rir(speech, room * 10.0)
    assert np.allclose(quiet, loud, atol=1e-5), float(np.abs(quiet - loud).max())
    assert 0.5 < augment.rms(quiet) / augment.rms(speech) < 2.0, augment.rms(quiet) / augment.rms(
        speech
    )


# -- the augmenter ----------------------------------------------------------


def test_augment_with_both_probabilities_zero_changes_nothing() -> None:
    speech = _tone(0.5)
    cfg = augment.validate({"p_noise": 0.0, "p_rir": 0.0})
    out, record = augment.augment(speech, cfg, [], [], np.random.default_rng(0))
    assert np.array_equal(out, speech), "audio was modified with augmentation off"
    assert record["noise"] is None and record["rir"] is None, record


def test_augment_records_what_it_applied() -> None:
    speech = _tone(0.5, amplitude=0.1)
    beds = [("cabin_a", _noise_bed(seconds=1.0))]
    rirs = [("cabin_a", _rir())]
    cfg = augment.validate({"p_noise": 1.0, "p_rir": 1.0, "snr_db": [5, 20]})
    _, record = augment.augment(speech, cfg, beds, rirs, np.random.default_rng(0))
    assert record["noise"] == "cabin_a", record
    assert record["rir"] == "cabin_a", record
    assert 5.0 <= record["snr_db"] <= 20.0, record["snr_db"]


def test_the_snr_stays_inside_the_configured_range() -> None:
    speech = _tone(0.4, amplitude=0.1)
    beds = [("cabin_a", _noise_bed(seconds=1.0))]
    cfg = augment.validate({"p_noise": 1.0, "p_rir": 0.0, "snr_db": [5, 20]})
    generator = np.random.default_rng(7)
    drawn = [
        augment.augment(speech, cfg, beds, [], generator)[1]["snr_db"] for _ in range(50)
    ]
    assert all(5.0 <= value <= 20.0 for value in drawn), (min(drawn), max(drawn))
    assert len(set(drawn)) > 10, "the SNR is not being drawn at all"


def test_a_mixture_that_would_clip_is_scaled_not_clipped() -> None:
    """Scaling keeps the SNR; clipping would turn it into distortion."""
    speech = _tone(1.0, amplitude=0.9)
    beds = [("cabin_a", _noise_bed(seconds=1.0))]
    cfg = augment.validate({"p_noise": 1.0, "p_rir": 0.0, "snr_db": [5, 5]})
    out, record = augment.augment(speech, cfg, beds, [], np.random.default_rng(0))
    assert float(np.max(np.abs(out))) <= augment.PEAK_CEILING + 1e-6, np.abs(out).max()
    assert record["scale"] < 1.0, record
    # Undo the scale and the SNR the mixer aimed for is still there: the whole
    # point of scaling rather than clipping.
    noise = out - speech * record["scale"]
    measured = 20.0 * np.log10(augment.rms(speech * record["scale"]) / augment.rms(noise))
    assert abs(measured - 5.0) < 0.5, measured


def test_an_inert_augmenter_is_a_no_op() -> None:
    speech = _tone(0.5)
    memset = augment.Augmenter({})
    assert memset.active is False, memset.describe()
    out, record = memset.apply(speech)
    assert np.array_equal(out, speech), "an inert augmenter modified the audio"
    assert record["noise"] is None and record["rir"] is None, record


def test_a_missing_noise_folder_is_an_error_not_a_silent_clean_run() -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        (root / "noise").mkdir()
        try:
            _augmenter(root, p_rir=0.0)
        except ValueError as error:
            assert "noise" in str(error), error
            return
    raise AssertionError("p_noise was set with an empty noise folder and nothing complained")


def test_a_spectrogram_augment_block_is_refused() -> None:
    try:
        augment.Augmenter.from_config({"augment": {"stage": "spectrogram", "p_noise": 0.5}})
    except ValueError as error:
        assert "waveform" in str(error), error
        return
    raise AssertionError("a spectrogram-domain augmentation stage was accepted")


# -- augmentation at window time --------------------------------------------


def test_two_epochs_of_one_clip_are_two_variants() -> None:
    """The whole point of moving the mix into the loop: no repeated variant."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        _beds_and_rirs(root)
        _, examples = _cached(root, rows=2)
        before = np.load(examples[0].media).copy()
        window = shape.Window(frames=FRAMES)
        augmenter = _augmenter(root)

        first = data.collate(examples[:1], window, augmenter=augmenter)["features"]
        second = data.collate(examples[:1], window, augmenter=augmenter)["features"]
        assert not np.allclose(first, second), "both epochs were handed the same variant"
        # ... and the cache is still dry: augmentation happened on the window.
        assert np.array_equal(np.load(examples[0].media), before), "the cache was rewritten"


def test_the_window_augmentation_reaches_the_features() -> None:
    """A noisy window must not look like the clean one the cache holds."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        _beds_and_rirs(root)
        _, examples = _cached(root, rows=2)
        window = shape.Window(frames=FRAMES)

        dry = data.collate(examples[:1], window, augmenter=augment.Augmenter({}))["features"]
        plain = data.collate(examples[:1], window)["features"]
        assert np.allclose(dry, plain), "an inert augmenter is not a no-op"

        noisy = data.collate(
            examples[:1], window, augmenter=_augmenter(root, 0, p_rir=0.0)
        )["features"]
        # Noise lifts the quiet mel bands; a tone in quiet audio has a tall floor.
        assert float(noisy.min()) > float(dry.min()), (noisy.min(), dry.min())


def test_a_waveform_augmenter_never_touches_a_cached_logmel() -> None:
    """Replay is a spectrogram: the augmenter must leave it byte-for-byte alone."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        _beds_and_rirs(root)
        media = root / "replay.npy"
        array = np.random.default_rng(0).standard_normal((FRAMES, preprocess.N_MELS))
        np.save(media, array.astype(np.float32))
        example = data.Example(
            id="replay-0", speaker="s", text="play", media=media, kind="logmel"
        )
        window = shape.Window(frames=FRAMES)

        dry = data.collate([example], window)["features"]
        wet = data.collate([example], window, augmenter=_augmenter(root))["features"]
        assert np.array_equal(dry, wet), "a spectrogram was augmented as audio"


# -- the writer -------------------------------------------------------------


def test_writer_caches_dry_pcm_and_a_trainable_manifest() -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        tsv, clips_dir = _corpus(root, rows=4)
        _beds_and_rirs(root)
        out = root / "cache"

        assert (
            pcm_cache.main(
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

        summary = json.loads((out / "pcm_summary.json").read_text(encoding="utf-8"))
        assert summary["kept"] == 4, summary
        assert summary["sample_rate"] == preprocess.SAMPLE_RATE, summary
        assert summary["source_rates"] == {"32000": 4}, summary["source_rates"]
        assert summary["split"]["by"] == "clip", summary["split"]
        assert summary["split"]["train"] and summary["split"]["val"], summary["split"]
        # The cache says out loud that the mixing is the trainer's job.
        assert summary["augment"]["applied"] == "train-time", summary["augment"]

        examples = data.read_manifest(out / "manifest.jsonl")
        assert len(examples) == 4, len(examples)
        assert {example.kind for example in examples} == {"pcm"}, examples[0]

        # The bytes on disk are the band-limited clip and nothing else.
        clips = {clip.id: clip for clip in preprocess.load_clips(tsv, clips_dir)}
        for example in examples:
            audio, rate = preprocess.read_audio(clips[example.id].audio)
            expected = preprocess.resample(audio, rate).astype(pcm_cache.CACHE_DTYPE)
            assert np.array_equal(np.load(example.media), expected), example.id

        batch = data.collate(examples[:2], shape.Window(frames=FRAMES))
        assert batch["features"].shape == (2, FRAMES, preprocess.N_MELS), batch["features"].shape
        assert batch["features"].dtype == np.float32, batch["features"].dtype
        assert all(target for target in batch["targets"]), batch["targets"]
        assert batch["texts"] == [example.text for example in examples[:2]], batch["texts"]

        rows = [
            json.loads(line)
            for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert all(row["kind"] == "pcm" for row in rows), rows[0]
        assert all("augmentation" not in row for row in rows), rows[0]


def test_writer_is_deterministic_for_a_seed() -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        tsv, clips_dir = _corpus(root, rows=3)
        _beds_and_rirs(root)
        clips = preprocess.load_clips(tsv, clips_dir)
        first = pcm_cache.write_cache(clips, root / "a", seed=1)
        second = pcm_cache.write_cache(clips, root / "b", seed=1)
        assert first["kept"] == second["kept"] == 3, (first["kept"], second["kept"])
        assert first["split"] == second["split"], (first["split"], second["split"])
        for clip in clips:
            left = np.load(root / "a" / "pcm" / f"{clip.id}.npy")
            right = np.load(root / "b" / "pcm" / f"{clip.id}.npy")
            assert np.array_equal(left, right), clip.id


def test_writer_drops_clips_the_window_cannot_hold() -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        tsv, clips_dir = _corpus(root, rows=4, seconds=0.8)
        _write_wav(clips_dir / "long.wav", _tone(1.5), 32000)
        with (root / "recordings.tsv").open("a", encoding="utf-8") as handle:
            handle.write("driver\tlong.wav\ttoo long to hold\t0\t0\n")
        clips = preprocess.load_clips(tsv, clips_dir)
        summary = pcm_cache.write_cache(clips, root / "cache", max_seconds=1.0)
        assert summary["kept"] == 4, summary
        assert summary["dropped"] == {"longer_than_window": 1}, summary["dropped"]


def test_a_cached_clip_reaches_the_model_as_its_own_audio() -> None:
    """The window is cut from the waveform, so the features are the clip's own mel."""
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        _, examples = _cached(root, rows=2)

        # A window that fits inside the clip, so the crop is a crop and not a pad.
        frames = 50
        pcm = data.load_pcm(examples[0].media)
        samples = frames * HOP_SAMPLES
        assert pcm.shape[0] > samples, pcm.shape
        start = (pcm.shape[0] - samples) // 2
        expected = preprocess.log_mel(pcm[start : start + samples])
        expected_window, _ = data.fit_window(expected, frames)

        got, valid = data.pcm_window(pcm, frames, None)
        assert valid == frames, valid
        assert got.shape == (frames, preprocess.N_MELS), got.shape
        assert np.allclose(got, expected_window, atol=1e-5), float(
            np.abs(got - expected_window).max()
        )
        # Silence would not look like this: the clip is a tone, so most mel bands
        # are at the floor and one is loud.
        assert float(got.max() - np.median(got)) > 5.0, (got.max(), np.median(got))


def test_a_short_clip_is_padded_with_silence_not_wrapped() -> None:
    """Half a second of audio in a one-second window: the rest is real silence."""
    speech = _tone(0.5, amplitude=0.2)
    assert speech.shape[0] < FRAMES * HOP_SAMPLES
    mel, valid = data.pcm_window(speech, FRAMES, None)
    assert mel.shape == (FRAMES, preprocess.N_MELS), mel.shape
    # The padded frames matter to the loss -- silence is what the decoder will see
    # after the utterance -- but they must not be the loudest thing in the window.
    assert valid == FRAMES, valid
    assert float(mel[-20:].max()) < float(mel[:20].max()), (
        mel[-20:].max(),
        mel[:20].max(),
    )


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
