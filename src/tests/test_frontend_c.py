"""The C sidecar has to produce the same frames as the cache and the graph.

The extractor ships with the model, so "the app computes the mel" is a claim about
numbers, not an architecture.  This file compiles ``src/c/mel_frontend.c``, loads
the tables ``stt.frontend.save_tables`` writes, and checks its output against both
``preprocess.log_mel`` (what training cached) and ``frontend.MelFrontEnd`` (what
the exported graph runs) on the same PCM.  A failure here means the phone would
feed the integer graph inputs it never saw, which surfaces only as bad WER.

Run either with pytest or directly: ``python src/tests/test_frontend_c.py``.
"""

from __future__ import annotations

import ctypes
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

SRC = pathlib.Path(__file__).resolve().parents[1]
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from stt import frontend, preprocess, shape

FRAMES = shape.DEFAULT_FRAMES
SOURCE = SRC / "c" / "mel_frontend.c"

_BUILD_ROOT = pathlib.Path(tempfile.mkdtemp(prefix="stt-frontend-c-"))


def _pcm(samples: int, seed: int = 0) -> np.ndarray:
    """Same signal the graph parity test uses: a sweep plus noise, no empty bin."""
    rng = np.random.default_rng(seed)
    times = np.arange(samples, dtype=np.float32) / preprocess.SAMPLE_RATE
    tone = 0.2 * np.sin(2.0 * np.pi * (300.0 + 2500.0 * times / times[-1]) * times)
    return (tone + 0.02 * rng.standard_normal(samples)).astype(np.float32)


def _compile() -> pathlib.Path:
    """Build the sidecar.  A missing compiler fails the test, it does not skip it."""
    compiler = next(
        (shutil.which(name) for name in ("cc", "gcc", "clang") if shutil.which(name)), None
    )
    if compiler is None:
        raise AssertionError(
            "no C compiler found (cc, gcc or clang); the sidecar parity test cannot run"
        )
    library = _BUILD_ROOT / "libmel_frontend.so"
    if not library.exists():
        subprocess.run(
            [compiler, "-O2", "-std=c99", "-shared", "-fPIC", "-o", str(library), str(SOURCE), "-lm"],
            check=True,
            capture_output=True,
        )
    return library


class _Sidecar:
    """ctypes binding for the opaque handle the header exposes."""

    def __init__(self, library: pathlib.Path, table_file: pathlib.Path) -> None:
        self.lib = ctypes.CDLL(str(library))
        self.lib.stt_frontend_size.restype = ctypes.c_size_t
        self.lib.stt_frontend_load.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
        self.lib.stt_frontend_load.restype = ctypes.c_int
        self.lib.stt_frontend_free.argtypes = [ctypes.c_void_p]
        self.lib.stt_frontend_error.argtypes = [ctypes.c_void_p]
        self.lib.stt_frontend_error.restype = ctypes.c_char_p
        self.lib.stt_frontend_samples.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.stt_frontend_samples.restype = ctypes.c_int
        self.lib.stt_frontend_frames.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.stt_frontend_frames.restype = ctypes.c_int
        self.lib.stt_frontend_run.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.stt_frontend_run.restype = ctypes.c_int

        self._storage = (ctypes.c_ubyte * self.lib.stt_frontend_size())()
        self.handle = ctypes.cast(self._storage, ctypes.c_void_p)
        self.loaded = self.lib.stt_frontend_load(str(table_file).encode(), self.handle) == 0

    @property
    def error(self) -> str:
        return self.lib.stt_frontend_error(self.handle).decode()

    def run(self, pcm: np.ndarray, frames: int = FRAMES) -> np.ndarray:
        out = np.zeros(frames * preprocess.N_MELS, dtype=np.float32)
        code = self.lib.stt_frontend_run(
            self.handle,
            pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(pcm.size),
            int(frames),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if code != 0:
            raise AssertionError(f"stt_frontend_run failed: {self.error}")
        return out.reshape(frames, preprocess.N_MELS)

    def close(self) -> None:
        self.lib.stt_frontend_free(self.handle)


def _with_sidecar():
    """Build, load, hand the sidecar to the caller, then free it."""
    library = _compile()
    directory = pathlib.Path(tempfile.mkdtemp(dir=_BUILD_ROOT))
    tables = frontend.save_tables(directory)
    sidecar = _Sidecar(library, pathlib.Path(tables["binary"]))
    if not sidecar.loaded:
        raise AssertionError(f"the sidecar refused its own table file: {sidecar.error}")
    return sidecar, tables


def test_the_c_sidecar_matches_the_cache_writer() -> None:
    """C and numpy are the same preprocessor on the same 5.0 s of audio."""
    sidecar, _ = _with_sidecar()
    try:
        pcm = _pcm(frontend.samples_for(FRAMES))
        got = sidecar.run(pcm)
        expected = preprocess.log_mel(pcm)[:FRAMES]
        delta = float(np.abs(got - expected).max())
        print(f"  C vs numpy log_mel: max |delta| = {delta:.3e}")
        assert got.shape == expected.shape, (got.shape, expected.shape)
        assert np.isfinite(got).all()
        assert delta < 1e-3, f"the sidecar differs from the cached features by {delta:.2e}"
    finally:
        sidecar.close()


def test_the_c_sidecar_matches_the_graph_front_end() -> None:
    """C and the exported graph agree, so the app and the model agree."""
    import torch

    sidecar, _ = _with_sidecar()
    try:
        pcm = _pcm(frontend.samples_for(FRAMES), seed=7)
        got = sidecar.run(pcm)
        module = frontend.MelFrontEnd(FRAMES)
        with torch.no_grad():
            graph = module(torch.from_numpy(pcm)[None])[0].numpy()
        delta = float(np.abs(got - graph).max())
        print(f"  C vs graph front-end: max |delta| = {delta:.3e}")
        assert delta < 1e-3, f"the sidecar differs from the graph by {delta:.2e}"
    finally:
        sidecar.close()


def test_the_sidecar_reports_the_frames_the_graph_keeps() -> None:
    """The sidecar's own arithmetic on the pinned shape: 501 frames, keep 500."""
    sidecar, _ = _with_sidecar()
    try:
        samples = sidecar.lib.stt_frontend_samples(sidecar.handle, FRAMES)
        assert samples == frontend.samples_for(FRAMES), samples
        assert samples == int(round(5.0 * preprocess.SAMPLE_RATE))
        frames = sidecar.lib.stt_frontend_frames(sidecar.handle, samples)
        assert frames == FRAMES + 1, frames
    finally:
        sidecar.close()


def test_a_wrong_length_input_is_refused_not_padded() -> None:
    """A 4.9 s buffer must not be quietly stretched into the 5.0 s window."""
    sidecar, _ = _with_sidecar()
    try:
        short = _pcm(frontend.samples_for(FRAMES) - 1)
        out = np.zeros(FRAMES * preprocess.N_MELS, dtype=np.float32)
        code = sidecar.lib.stt_frontend_run(
            sidecar.handle,
            short.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(short.size),
            int(FRAMES),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        assert code != 0, "the sidecar accepted an input of the wrong length"
    finally:
        sidecar.close()


def test_a_truncated_table_file_is_refused() -> None:
    """Half a table file is a load error, not a half-correct spectrogram."""
    library = _compile()
    directory = pathlib.Path(tempfile.mkdtemp(dir=_BUILD_ROOT))
    full = frontend.save_tables(directory)
    truncated = directory / "truncated.bin"
    data = pathlib.Path(full["binary"]).read_bytes()
    truncated.write_bytes(data[: len(data) // 2])

    sidecar = _Sidecar(library, truncated)
    try:
        assert not sidecar.loaded, "a truncated table file was accepted"
        assert "truncated" in sidecar.error, sidecar.error
    finally:
        sidecar.close()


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
