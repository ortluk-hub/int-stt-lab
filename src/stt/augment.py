"""Waveform augmentation for the fine-tune stage.

When it runs
------------
Per epoch, in the training loop: ``Augmenter`` is handed each PCM window as the
trainer builds a batch, so a clip seen fifteen times is fifteen variants.  The
fine-tune cache on disk stays dry (``stt.pcm_cache``), because a variant baked
into the cache is the only variant the model ever sees, and it is also the one
that gets convolved twice the moment the loop mixes its own reverb on top.

Why the waveform
----------------
Reverb is a convolution: ``y[t] = sum_k h[k] x[t-k]``.  A log-mel spectrogram has
already thrown phase away and taken a magnitude, so no operation on it
corresponds to that convolution -- the closest a spectrogram-domain recipe gets
is smoothing the magnitude with ``|H|``, which is a different signal, not an
approximation of the same one.  Noise is additive and *could* be added in either
domain, but adding it after a log is not the same mixture: a real noise floor
raises the quiet parts of an utterance, which is exactly the condition the model
has to handle in a car, and a log-domain add does not do that.

So the fine-tune corpus is cached as PCM and augmented here.  The config says
``augment.stage = "waveform"`` and this module is what honours it; the pretrain
cache stays log-mel because it needs no augmentation.

Order
-----
Reverb first, then noise.  The RIR models the channel from mouth to microphone;
the noise beds were recorded *at* the microphone inside a car, so they already
carry that car's response.  Convolving the noise again would double the reverb of
the recording it came from.

Level
-----
The trimmed result is scaled down if it would exceed full scale, never clipped.
Scaling by ``1/peak`` preserves the SNR the mixer chose; clipping replaces it with
harmonic distortion that the model has no reason to have learned.  The scale is
recorded, because it is part of what the clip is.

This module never sees the device front-end.  It outputs PCM at
``preprocess.SAMPLE_RATE`` and the cached samples are what the trainer turns into
log-mels, so the only sample-rate decision made here is the band-limited one
``preprocess.resample`` already makes.
"""

from __future__ import annotations

import copy
import pathlib

import numpy as np

from . import preprocess

# Beds and RIRs are ordinary audio files, so the suffix list is broad: what the
# user records will be whatever their phone wrote.
AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".ogg", ".opus", ".mp3", ".m4a"})

# Digital silence cannot carry an SNR (the gain would be infinite), so a bed below
# this RMS is treated as a broken file rather than as very quiet noise.
SILENT_RMS = 1e-6

# Full scale is 1.0; leave a hair of headroom because float16 PCM rounds.
PEAK_CEILING = 0.99


def rms(audio: np.ndarray) -> float:
    """Root-mean-square amplitude of a 1-D signal."""
    signal = np.asarray(audio, dtype=np.float64)
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(signal**2)))


def audio_files(directory: str | pathlib.Path) -> list[pathlib.Path]:
    """Every decodable audio file under ``directory``, in a stable order."""
    root = pathlib.Path(directory)
    if not root.is_dir():
        raise ValueError(f"{root} is not a directory")
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )


def _load_mono_32k(path: str | pathlib.Path) -> np.ndarray:
    audio, rate = preprocess.read_audio(path)
    return preprocess.resample(audio, rate)


def load_beds(directory: str | pathlib.Path) -> list[tuple[str, np.ndarray]]:
    """Decode a folder of noise recordings to 32 kHz mono, dropping silent files.

    A silent bed would ask for an infinite gain, so it is skipped rather than
    allowed to produce NaN mixtures halfway through a long run.  An empty folder
    is an error: the caller asked for noise and there is none.
    """
    beds: list[tuple[str, np.ndarray]] = []
    for path in audio_files(directory):
        audio = _load_mono_32k(path)
        if rms(audio) <= SILENT_RMS:
            continue
        beds.append((path.stem, audio))
    if not beds:
        raise ValueError(
            f"{directory} holds no usable noise: put car recordings there, or set "
            "augment.p_noise to 0 in the config to fine-tune without noise"
        )
    return beds


def load_rirs(directory: str | pathlib.Path) -> list[tuple[str, np.ndarray]]:
    """Decode a folder of room impulse responses to 32 kHz mono.

    Multi-channel files are averaged.  So are the RIRs, in effect: one averaged
    channel is a physically sensible mono capture, whereas picking the first
    channel of each would silently tie the corpus to one microphone angle.  The
    energy normalisation that removes the level difference happens in
    ``apply_rir``, not here, so the stored file stays as recorded.
    """
    rirs: list[tuple[str, np.ndarray]] = []
    for path in audio_files(directory):
        audio = _load_mono_32k(path)
        if rms(audio) <= SILENT_RMS:
            continue
        rirs.append((path.stem, audio))
    if not rirs:
        raise ValueError(
            f"{directory} holds no usable impulse responses: put car RIRs there, or "
            "set augment.p_rir to 0 in the config to fine-tune without reverb"
        )
    return rirs


def _circular_crop(bed: np.ndarray, length: int, rng: np.random.Generator | None) -> np.ndarray:
    """Take ``length`` samples of ``bed`` starting anywhere, wrapping once.

    Wrapping is better than tiling: tiling a short bed reproduces the same seam
    every ``len(bed)`` samples, which is a periodic click train the model would
    learn as a feature of "noise".
    """
    if bed.shape[0] == 0:
        raise ValueError("empty noise bed")
    start = 0 if rng is None or bed.shape[0] <= 1 else int(rng.integers(0, bed.shape[0]))
    indices = (start + np.arange(length)) % bed.shape[0]
    return bed[indices]


def mix_noise(
    speech: np.ndarray,
    bed: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add ``bed`` to ``speech`` at ``snr_db`` relative to the speech's own RMS.

    The SNR is defined against the whole clip, silence included.  That is a
    conservative reading on purpose: measured against speech-only frames, the same
    decibels would be a louder bed, and the clips in this corpus are the ones the
    user bothered to record, so their leading and trailing silence is real.
    """
    signal = np.asarray(speech, dtype=np.float32)
    noise = _circular_crop(np.asarray(bed, dtype=np.float32), signal.shape[0], rng)
    noise_rms = rms(noise)
    speech_rms = rms(signal)
    if noise_rms <= SILENT_RMS:
        raise ValueError("noise bed is silent over this clip; it cannot carry an SNR")
    gain = speech_rms / (noise_rms * 10.0 ** (snr_db / 20.0))
    return (signal + (gain * noise)).astype(np.float32)


def apply_rir(
    speech: np.ndarray, rir: np.ndarray, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Convolve ``speech`` with an energy-normalised RIR, keeping its length.

    Energy normalisation (``sum(h^2) = 1``) is what makes the RIR a change of
    timbre rather than a change of level: an RIR measured at 20 cm and one measured
    at 2 m differ by tens of dB, and without this the corpus would be augmented
    with volume, not with rooms.  The tail past the end of the clip is dropped, and
    said out loud: it is reverb the on-device window never hears either.
    """
    signal = np.asarray(speech, dtype=np.float32)
    kernel = np.asarray(rir, dtype=np.float64)
    energy = float(np.sqrt(np.sum(kernel**2)))
    if kernel.size == 0 or energy <= 0.0:
        raise ValueError("impulse response has no energy")
    kernel = (kernel / energy).astype(np.float32)
    if signal.size == 0:
        return signal

    # np.convolve is O(n*m) and an RIR at 32 kHz is thousands of taps, so a long
    # clip would spend seconds per example doing it the direct way.
    length = signal.size + kernel.size - 1
    size = 1 << max(int(length - 1).bit_length(), 1)
    spectrum = np.fft.rfft(signal, size) * np.fft.rfft(kernel, size)
    convolved = np.fft.irfft(spectrum, size)[: signal.size]
    return convolved.astype(np.float32)


def validate(cfg: dict) -> dict:
    """Check an ``augment`` config block and return it with defaults filled in.

    A config with no block at all is legitimate -- a clean cache is a useful
    baseline -- so an empty dict validates to "augment nothing".
    """
    resolved = {
        "snr_db": [5.0, 20.0],
        "p_noise": 0.0,
        "p_rir": 0.0,
        "stage": "waveform",
    }
    resolved.update({key: value for key, value in (cfg or {}).items() if key != "comment"})

    if resolved["stage"] != "waveform":
        raise ValueError(
            f"augment.stage is {resolved['stage']!r}; only 'waveform' is implemented, "
            "and a spectrogram-domain recipe cannot express a convolution"
        )

    snr = resolved["snr_db"]
    if not isinstance(snr, (list, tuple)) or len(snr) != 2:
        raise ValueError(f"augment.snr_db must be [low, high], got {snr!r}")
    low, high = float(snr[0]), float(snr[1])
    if not low <= high:
        raise ValueError(f"augment.snr_db must be ordered low to high, got {snr!r}")
    resolved["snr_db"] = [low, high]

    for key in ("p_noise", "p_rir"):
        probability = float(resolved[key])
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"augment.{key} must be a probability, got {probability!r}")
        resolved[key] = probability
    return resolved


def _record() -> dict:
    """The shape of an augmentation record: what was applied, and how loud it got."""
    return {"noise": None, "snr_db": None, "rir": None, "peak": None, "scale": 1.0}


def augment(
    speech: np.ndarray,
    cfg: dict,
    beds: list[tuple[str, np.ndarray]],
    rirs: list[tuple[str, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Apply the configured reverb and noise to one clip.

    Returns the augmented samples and a record of exactly what was applied.  The
    record is what makes a draw inspectable: a run whose summary says "70% noisy"
    is not reproducible unless the draw left behind which bed and which SNR it got.
    """
    resolved = validate(cfg)
    audio = np.asarray(speech, dtype=np.float32)
    record: dict = _record()

    if resolved["p_rir"] > 0.0 and rng.random() < resolved["p_rir"]:
        if not rirs:
            raise ValueError("augment.p_rir is set but no impulse responses were loaded")
        name, rir = rirs[int(rng.integers(0, len(rirs)))]
        audio = apply_rir(audio, rir, rng)
        record["rir"] = name

    if resolved["p_noise"] > 0.0 and rng.random() < resolved["p_noise"]:
        if not beds:
            raise ValueError("augment.p_noise is set but no noise beds were loaded")
        low, high = resolved["snr_db"]
        snr_db = float(rng.uniform(low, high))
        name, bed = beds[int(rng.integers(0, len(beds)))]
        audio = mix_noise(audio, bed, snr_db, rng)
        record["noise"] = name
        record["snr_db"] = round(snr_db, 3)

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    record["peak"] = round(peak, 6)
    if peak > PEAK_CEILING:
        scale = PEAK_CEILING / peak
        audio = (audio * scale).astype(np.float32)
        record["scale"] = round(scale, 6)

    return audio, record


class Augmenter:
    """The ``augment`` block, resolved once and applied to training windows.

    One instance per run, holding its own generator: every ``apply`` advances it,
    so consecutive epochs draw different rooms and different SNRs from the same
    clip.  Loading the beds and RIRs happens in ``from_config`` and nowhere else,
    because decoding a folder of car recordings per batch would cost more than the
    forward pass.

    An augmenter with both probabilities at zero is legitimate -- it is what a
    config with no ``augment`` block resolves to -- and it loads nothing.

    The SNR is measured over the window it is given, padded silence included (see
    ``mix_noise``).  A window that is mostly padding therefore gets a bed relative
    to that quieter RMS rather than to the speech alone.
    """

    def __init__(
        self,
        cfg: dict,
        beds: list[tuple[str, np.ndarray]] | None = None,
        rirs: list[tuple[str, np.ndarray]] | None = None,
        seed: int | list[int] = 0,
    ) -> None:
        if not isinstance(cfg, dict):
            raise ValueError("the augment block must be a JSON object")
        self.cfg = validate(cfg)
        self.beds = list(beds or ())
        self.rirs = list(rirs or ())
        self.rng = np.random.default_rng(seed)

    @property
    def active(self) -> bool:
        """Whether this augmenter will change a window at all."""
        return self.cfg["p_noise"] > 0.0 or self.cfg["p_rir"] > 0.0

    @classmethod
    def from_config(
        cls,
        config: dict | None,
        *,
        noise_dir: str | pathlib.Path | None = None,
        rir_dir: str | pathlib.Path | None = None,
        seed: int | list[int] = 0,
    ) -> "Augmenter":
        """Resolve a stage config into an augmenter, decoding the audio it needs.

        A probability above zero with no folder named -- or an empty one -- is an
        error rather than a quiet fallback to clean audio: a run that believes it
        trained on car noise and did not is worse than one that stopped.
        """
        if config is not None and not isinstance(config, dict):
            raise ValueError("the config must be a JSON object")
        block = (config or {}).get("augment") or {}
        if not isinstance(block, dict):
            raise ValueError("the augment block must be a JSON object")
        resolved = validate(block)

        beds: list[tuple[str, np.ndarray]] = []
        rirs: list[tuple[str, np.ndarray]] = []
        if resolved["p_noise"] > 0.0:
            source = noise_dir if noise_dir is not None else block.get("noise_beds")
            if not source:
                raise ValueError(
                    "augment.p_noise is set but the config names no augment.noise_beds folder"
                )
            beds = load_beds(source)
        if resolved["p_rir"] > 0.0:
            source = rir_dir if rir_dir is not None else block.get("rir")
            if not source:
                raise ValueError("augment.p_rir is set but the config names no augment.rir folder")
            rirs = load_rirs(source)
        return cls(resolved, beds, rirs, seed)

    def with_seed(self, seed: int | list[int]) -> "Augmenter":
        """A twin sharing the decoded beds and RIRs, with its own generator.

        Validation needs the same augmentation twice -- once per epoch -- so that
        its loss is comparable between epochs; the training stream is the one that
        re-draws.  Sharing the arrays keeps a second copy of an hour of noise out
        of memory.
        """
        twin = copy.copy(self)
        twin.rng = np.random.default_rng(seed)
        return twin

    def apply(self, speech: np.ndarray) -> tuple[np.ndarray, dict]:
        """Augment one window; returns the samples and what was applied."""
        audio = np.asarray(speech, dtype=np.float32)
        if not self.active:
            return audio, _record()
        return augment(audio, self.cfg, self.beds, self.rirs, self.rng)

    def describe(self) -> dict:
        """What a run summary should record about the augmentation it used."""
        return {
            "stage": self.cfg["stage"],
            "active": self.active,
            "snr_db": list(self.cfg["snr_db"]),
            "p_noise": self.cfg["p_noise"],
            "p_rir": self.cfg["p_rir"],
            "noise_beds": len(self.beds),
            "rirs": len(self.rirs),
        }
