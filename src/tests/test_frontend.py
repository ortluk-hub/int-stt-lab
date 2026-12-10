"""The front-end is one definition executed three ways; this file proves it.

The model takes log-mels, not audio, so the extractor ships with it.  Three code
paths have to agree on the same PCM:

* ``stt.preprocess.log_mel`` -- numpy, the corpus pass that fills the cache.
* ``stt.frontend.MelFrontEnd`` -- the same tables as fixed operators, which is what
  the deployment package runs instead of trusting the app.
* the C sidecar -- ``test_frontend_c.py``, which loads ``frontend.bin`` and has no
  formula of its own.

A test here failing means training and deployment disagree about the input, which
is the one class of bug the integer graph cannot report as anything but bad WER.

Run either with pytest or directly: ``python src/tests/test_frontend.py``.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from stt import frontend, preprocess, shape

FRAMES = shape.DEFAULT_FRAMES


def _pcm(samples: int, seed: int = 0) -> np.ndarray:
    """Deterministic wideband signal: noise plus a swept tone, so no bin is empty."""
    rng = np.random.default_rng(seed)
    times = np.arange(samples, dtype=np.float32) / preprocess.SAMPLE_RATE
    tone = 0.2 * np.sin(2.0 * np.pi * (300.0 + 2500.0 * times / times[-1]) * times)
    return (tone + 0.02 * rng.standard_normal(samples)).astype(np.float32)


def test_the_graph_front_end_matches_the_cache_writer() -> None:
    """numpy ``log_mel`` and the module are the same arithmetic on the same PCM."""
    import torch

    pcm = _pcm(frontend.samples_for(FRAMES))
    expected = preprocess.log_mel(pcm)[:FRAMES]

    module = frontend.MelFrontEnd(FRAMES)
    with torch.no_grad():
        got = module(torch.from_numpy(pcm)[None])[0].numpy()

    assert got.shape == (FRAMES, preprocess.N_MELS), got.shape
    assert np.isfinite(got).all()
    delta = float(np.abs(got - expected).max())
    assert delta < 1e-3, f"graph front-end differs from the cache writer by {delta:.2e} in the log"


def test_the_graph_front_end_keeps_the_floor_like_the_cache() -> None:
    """Digital silence is the log floor, not -inf, in both paths."""
    import torch

    pcm = np.zeros(frontend.samples_for(FRAMES), dtype=np.float32)
    module = frontend.MelFrontEnd(FRAMES)
    with torch.no_grad():
        got = module(torch.from_numpy(pcm)[None])[0].numpy()
    expected = np.log(preprocess.LOG_FLOOR)
    assert np.allclose(got, expected, atol=1e-4), (got.min(), got.max(), expected)


def test_the_module_refuses_audio_it_was_not_pinned_to() -> None:
    """A graph compiled for 5.0 s must not quietly accept 4.9 s."""
    import torch

    module = frontend.MelFrontEnd(FRAMES)
    short = torch.zeros(1, frontend.samples_for(FRAMES) - 1)
    try:
        module(short)
    except frontend.FrontEndError as error:
        assert "crop before the front-end" in str(error), error
        return
    raise AssertionError("the front-end accepted an input of the wrong length")


def test_the_tables_are_the_cache_writers_numbers() -> None:
    """The window, bank and constants come from ``preprocess``, not a copy."""
    cos, sin = frontend.dft_basis()
    assert cos.shape == (frontend.BINS, frontend.WIN_SAMPLES)
    assert sin.shape == cos.shape
    assert np.allclose(frontend.window(), np.hanning(frontend.WIN_SAMPLES), atol=0.0)
    assert np.allclose(frontend.mel_bank(), preprocess.mel_filterbank(), atol=0.0)

    constants = frontend.constants()
    assert constants["sample_rate"] == preprocess.SAMPLE_RATE
    assert constants["n_fft"] == preprocess.N_FFT
    assert constants["hop_samples"] == int(round(shape.HOP_SECONDS * preprocess.SAMPLE_RATE))
    assert constants["win_samples"] == int(round(preprocess.WIN_SECONDS * preprocess.SAMPLE_RATE))


def test_a_saved_table_file_reads_back_identical_and_is_versioned() -> None:
    """The sidecar loads numbers, so the file has to survive a round trip exactly."""
    with tempfile.TemporaryDirectory() as folder:
        written = frontend.save_tables(folder)
        header = json.loads(pathlib.Path(written["manifest"]).read_text(encoding="utf-8"))
        assert header["frontend_version"] == frontend.FRONTEND_VERSION
        assert header["sha256"] == written["constants"]["sha256"]

        tables = frontend.read_tables(written["binary"])
    cos, sin = frontend.dft_basis()
    assert tables["log_floor"] == float(np.float32(preprocess.LOG_FLOOR))
    assert np.array_equal(tables["window"], frontend.window())
    assert np.array_equal(tables["dft_cos"], cos)
    assert np.array_equal(tables["dft_sin"], sin)
    assert np.array_equal(tables["mel"], frontend.mel_bank())


def test_a_stale_table_file_is_refused() -> None:
    """A table file written for another geometry must not load beside this model."""
    with tempfile.TemporaryDirectory() as folder:
        written = frontend.save_tables(folder)
        try:
            frontend.read_tables(written["binary"], n_mels=preprocess.N_MELS - 1)
        except frontend.FrontEndError as error:
            assert "do not match" in str(error), error
            return
    raise AssertionError("a table file with the wrong mel count was accepted")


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
