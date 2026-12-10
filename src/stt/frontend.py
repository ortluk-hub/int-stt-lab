"""The mel front-end as a shippable artifact, not as a training detail.

The model does not take audio: it takes a fixed `[frames, n_mels]` log-mel window.
So the program that turns PCM into that window is part of the model, and the
deployment package is not complete without it.  A front-end that is "the same,
roughly" is the quietest failure mode in this project -- a phone that uses a
symmetric Hann window where the cache used a periodic one, or a 20 Hz mel floor
where the cache used 0 Hz, produces inputs the integer graph never saw and an
error nobody can attribute.

This module removes the possibility instead of testing for it.  Every constant is
read from ``stt.preprocess``, the same module the corpus pass runs, and the
derived tables -- Hann window, DFT basis, mel bank -- are computed once here and
used three ways:

* ``MelFrontEnd``: the tables as fixed operators inside the exported graph, so the
  artifact takes PCM and ends at logits.
* ``save_tables``: the same numbers in a binary file the C sidecar loads, so the
  app's extractor holds no formula of its own and cannot drift from the graph.
* The corpus pass: ``stt.preprocess.log_mel`` computes the same arithmetic in
  numpy, cached ahead of training for speed only.

Packaging is about the contract, not the device.  The front-end is shipped so the
app cannot hold a second, drifting copy of these numbers; it does not have to run
on the NPU.  CPU in a sidecar, CPU inside the graph, or NPU -- all three are
fine as long as the frames match, which is what the tests compare.

Same arithmetic, one definition.  The tests in ``test_frontend.py`` check the
numpy path against the graph path and against the C sidecar on the same PCM, so a
change to any of the three fails at import time rather than on device.

Two things are deliberately *not* here:

* Resampling.  The device is handed 32 kHz PCM and never needs it; the corpus
  pass band-limits 48 kHz material before decimating (``preprocess.resample``).
  The graph therefore refuses anything but 32 kHz, which is the honest contract.
* Cropping.  The graph emits ``frames + 1`` frames for ``frames`` hops of audio,
  exactly as ``preprocess.log_mel`` does, and keeps the first ``frames`` of them.
  A caller that wants a different crop crops the PCM before it gets here.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct

import numpy as np

from . import preprocess, shape

#: Bumped when the numbers below or the table layout change.  It travels in the
#: sidecar's ``frontend.json`` and in the graph's metadata, so a mismatch between
#: a model and the extractor shipped beside it is detectable instead of silent.
FRONTEND_VERSION = 1

MAGIC = b"STTFE001"

#: Samples per analysis window and per frame hop, in samples at 32 kHz.
WIN_SAMPLES = int(round(preprocess.WIN_SECONDS * preprocess.SAMPLE_RATE))
HOP_SAMPLES = int(round(shape.HOP_SECONDS * preprocess.SAMPLE_RATE))
N_FFT = preprocess.N_FFT
#: Non-negative frequency bins of an ``N_FFT`` real transform.
BINS = N_FFT // 2 + 1


class FrontEndError(ValueError):
    """A front-end table file or an input does not match the contract."""


def constants(n_mels: int = preprocess.N_MELS) -> dict:
    """The numbers a device extractor has to agree with."""
    return {
        "frontend_version": FRONTEND_VERSION,
        "sample_rate": preprocess.SAMPLE_RATE,
        "n_mels": int(n_mels),
        "n_fft": N_FFT,
        "win_samples": WIN_SAMPLES,
        "hop_samples": HOP_SAMPLES,
        "win_seconds": preprocess.WIN_SECONDS,
        "hop_seconds": shape.HOP_SECONDS,
        "fmin_hz": preprocess.FMIN_HZ,
        "log_floor": preprocess.LOG_FLOOR,
        "mel_scale": "htk",
        "window": "hann_symmetric",
        "pad": "reflect",
        "input_dtype": "float32",
        "input_rate_hz": preprocess.SAMPLE_RATE,
    }


def window() -> np.ndarray:
    """Symmetric Hann of ``WIN_SAMPLES``, exactly ``np.hanning`` as the cache uses."""
    if not hasattr(window, "_cache"):
        window._cache = np.hanning(WIN_SAMPLES).astype(np.float32)  # type: ignore[attr-defined]
    return window._cache  # type: ignore[attr-defined]


def dft_basis() -> tuple[np.ndarray, np.ndarray]:
    """Windowed cosine and sine bases, ``[BINS, WIN_SAMPLES]`` each.

    ``rfft`` of a frame zero-padded to ``N_FFT`` is a sum of these two, so a
    convolution with them *is* the transform -- one Conv node in the graph rather
    than an STFT op that the converter may not accept, and a table the sidecar can
    load instead of an FFT it has to get bit-identical.
    """
    if not hasattr(dft_basis, "_cache"):
        offsets = np.arange(WIN_SAMPLES, dtype=np.float64)
        angles = 2.0 * np.pi * np.outer(np.arange(BINS, dtype=np.float64), offsets) / N_FFT
        taper = window().astype(np.float64)
        dft_basis._cache = (  # type: ignore[attr-defined]
            (np.cos(angles) * taper).astype(np.float32),
            (np.sin(angles) * taper).astype(np.float32),
        )
    return dft_basis._cache  # type: ignore[attr-defined]


def mel_bank(n_mels: int = preprocess.N_MELS) -> np.ndarray:
    """The triangular bank the cache multiplies by, ``[n_mels, BINS]``."""
    return np.ascontiguousarray(
        preprocess.mel_filterbank(n_mels=n_mels, n_fft=N_FFT, sample_rate=preprocess.SAMPLE_RATE),
        dtype=np.float32,
    )


def samples_for(frames: int) -> int:
    """PCM samples a ``frames``-frame window consumes: ``frames`` hops of audio."""
    if frames < 1:
        raise FrontEndError(f"a {frames}-frame window is empty")
    return int(frames) * HOP_SAMPLES


class MelFrontEnd:
    """Build the torch module lazily, so importing ``stt`` never needs torch."""

    def __new__(cls, frames: int = shape.DEFAULT_FRAMES, n_mels: int = preprocess.N_MELS):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        cos, sin = dft_basis()
        bank = mel_bank(n_mels)

        class _MelFrontEnd(nn.Module):
            """PCM ``[batch, frames * hop]`` in, log-mel ``[batch, frames, n_mels]`` out.

            The two convolutions are fixed weights, never trained and never
            quantised: the first is the DFT (cosine and sine bases stacked as
            output channels), the second is the mel bank as a 1x1 conv.  They are
            registered as buffers and called with ``F.conv1d`` rather than being
            ``nn.Conv1d`` modules, so ``stt.qat`` cannot wrap them -- an int8
            transform would quantise the amplitudes *before* the log and throw away
            exactly the small bins that dominate quiet speech.
            """

            samples = samples_for(frames)
            output_frames = int(frames)
            mel_bins = int(n_mels)

            def __init__(self) -> None:
                super().__init__()
                # Conv1d wants [out_channels, in_channels, kernel]: one input
                # channel, one output channel per (bin, phase) pair.
                weight = np.concatenate([cos, sin], axis=0)[:, None, :]
                self.register_buffer("frontend_dft_weight", torch.from_numpy(np.ascontiguousarray(weight)))
                self.register_buffer(
                    "frontend_mel_weight", torch.from_numpy(np.ascontiguousarray(bank[:, :, None]))
                )
                self.pad = WIN_SAMPLES // 2
                self.hop = HOP_SAMPLES
                self.floor = float(preprocess.LOG_FLOOR)

            def forward(self, pcm):
                if pcm.dim() != 2:
                    raise FrontEndError(f"pcm must be [batch, samples], got {tuple(pcm.shape)}")
                if pcm.shape[1] != self.samples:
                    raise FrontEndError(
                        f"the graph is pinned to {self.samples} samples ({self.output_frames} frames "
                        f"at a {HOP_SAMPLES}-sample hop), got {pcm.shape[1]}; crop before the front-end"
                    )
                # Reflect padding, as preprocess.log_mel does: the first and last
                # frames see the signal mirrored, not a fade-in from silence.
                signal = F.pad(pcm.unsqueeze(1), (self.pad, self.pad), mode="reflect")
                spectrum = F.conv1d(signal, self.frontend_dft_weight, stride=self.hop)
                real, imag = spectrum.split(BINS, dim=1)
                power = real * real + imag * imag
                mel = F.conv1d(power, self.frontend_mel_weight)
                return torch.log(torch.clamp(mel, min=self.floor)).transpose(1, 2)[
                    :, : self.output_frames, :
                ]

        return _MelFrontEnd()


def save_tables(directory: str | pathlib.Path, n_mels: int = preprocess.N_MELS) -> dict:
    """Write the front-end tables and their header for the C sidecar to load.

    The sidecar holds no formula of its own: it reads these numbers, so the graph,
    the training cache and the app are the same preprocessor by construction.  The
    header carries the same ``FRONTEND_VERSION`` as the model and the SHA-256 of
    the binary, so a stale table file next to a newer model is a load error.
    """
    out = pathlib.Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    cos, sin = dft_basis()
    bank = mel_bank(n_mels)
    header = constants(n_mels)
    dims = struct.pack("<7i", 1, N_FFT, WIN_SAMPLES, HOP_SAMPLES, WIN_SAMPLES // 2, int(n_mels), BINS)
    # The log floor travels in the file too: the sidecar applies it without being
    # told, so no caller can hand it a value the graph does not use.
    floor = struct.pack("<f", np.float32(preprocess.LOG_FLOOR))

    binary = out / "frontend.bin"
    with binary.open("wb") as handle:
        handle.write(MAGIC)
        handle.write(dims)
        handle.write(floor)
        for array in (window(), cos, sin, bank):
            handle.write(np.ascontiguousarray(array, dtype="<f4").tobytes())

    header["sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    header["layout"] = [
        "log_floor(float32)",
        "window[win]",
        "dft_cos[bins, win]",
        "dft_sin[bins, win]",
        "mel[n_mels, bins]",
    ]
    manifest = out / "frontend.json"
    manifest.write_text(json.dumps(header, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"binary": str(binary), "manifest": str(manifest), "constants": header}


def read_tables(path: str | pathlib.Path, n_mels: int = preprocess.N_MELS) -> dict:
    """Read a table file back into arrays, refusing a mismatched contract."""
    with open(path, "rb") as handle:
        magic = handle.read(len(MAGIC))
        if magic != MAGIC:
            raise FrontEndError(f"{path}: bad magic {magic!r}, expected {MAGIC!r}")
        version, n_fft, win, hop, pad, mels, bins = struct.unpack("<7i", handle.read(7 * 4))
        if (version, n_fft, win, hop, pad, mels, bins) != (
            1, N_FFT, WIN_SAMPLES, HOP_SAMPLES, WIN_SAMPLES // 2, int(n_mels), BINS
        ):
            raise FrontEndError(
                f"{path}: tables {(version, n_fft, win, hop, pad, mels, bins)} do not match the "
                f"front-end {(1, N_FFT, WIN_SAMPLES, HOP_SAMPLES, WIN_SAMPLES // 2, int(n_mels), BINS)}"
            )

        floor, = struct.unpack("<f", handle.read(4))
        if float(floor) != float(np.float32(preprocess.LOG_FLOOR)):
            raise FrontEndError(
                f"{path}: log floor {float(floor)!r} does not match the front-end's "
                f"{preprocess.LOG_FLOOR!r}; a quieter floor would change every mel value"
            )

        def read(count: int) -> np.ndarray:
            return np.frombuffer(handle.read(count * 4), dtype="<f4").copy()

        return {
            "log_floor": float(floor),
            "window": read(win),
            "dft_cos": read(bins * win).reshape(bins, win),
            "dft_sin": read(bins * win).reshape(bins, win),
            "mel": read(mels * bins).reshape(mels, bins),
        }
