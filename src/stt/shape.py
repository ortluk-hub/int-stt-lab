"""The one input shape the on-device graph is compiled at.

HTP context binaries are static.  Batch and time are baked in when
``qairt-converter`` builds the binary, so a graph exported with symbolic axes
either fails there or produces something the runtime refuses to load.  The
training graphs stay dynamic -- they have to, since the loop feeds whatever
batch and crop it likes -- and only the graph handed to the converter is pinned.

``DEFAULT_FRAMES`` is 5.0 s at the 10 ms hop the log-mel front-end uses.  The
two stride-2 convolutions take every fourth frame, so a full window is 125 CTC
steps, about 25 characters per second: comfortably above speech, and the
smallest window that still holds the utterances this model exists for (street
addresses and media commands).  Longer speech is handled by running the window
over the audio and concatenating the transcripts, not by growing the graph --
a longer window is a slower binary on every utterance, not just the long ones.
"""

from __future__ import annotations

from dataclasses import dataclass

HOP_SECONDS = 0.010
DEFAULT_FRAMES = 500
DEFAULT_BATCH = 1


def conv_length(
    length: int, kernel: int = 5, stride: int = 2, padding: int | None = None
) -> int:
    """Output length of one strided convolution, matching ``nn.Conv1d``."""
    pad = kernel // 2 if padding is None else padding
    return (length + 2 * pad - kernel) // stride + 1


def ctc_steps(
    frames: int, blocks: int = 2, kernel: int = 5, stride: int = 2
) -> int:
    """Number of CTC time steps the encoder produces for ``frames`` input frames."""
    length = int(frames)
    for _ in range(blocks):
        length = conv_length(length, kernel=kernel, stride=stride)
        if length < 1:
            raise ValueError(
                f"{frames} frames is too short for {blocks} stride-{stride} blocks"
            )
    return length


def input_steps(
    input_frames, blocks: int = 2, kernel: int = 5, stride: int = 2
) -> list[int]:
    """Map per-example valid frame counts to the CTC input lengths they imply.

    A batch is right-padded to a fixed window, but the loss must not be told the
    padded frames are speech: the encoder happily emits logits over them, and
    CTC would then teach the model to transcribe the padding.
    """
    return [ctc_steps(int(frames), blocks=blocks, kernel=kernel, stride=stride) for frames in input_frames]


@dataclass(frozen=True)
class Window:
    """A fixed feature window, in frames."""

    frames: int = DEFAULT_FRAMES
    batch: int = DEFAULT_BATCH
    hop_seconds: float = HOP_SECONDS

    def __post_init__(self) -> None:
        if self.frames < 1:
            raise ValueError(f"frames must be positive, got {self.frames}")
        if self.batch < 1:
            raise ValueError(f"batch must be positive, got {self.batch}")

    @property
    def seconds(self) -> float:
        return self.frames * self.hop_seconds

    def steps(self, blocks: int = 2, kernel: int = 5, stride: int = 2) -> int:
        return ctc_steps(self.frames, blocks=blocks, kernel=kernel, stride=stride)

    @classmethod
    def from_seconds(cls, seconds: float, batch: int = DEFAULT_BATCH) -> "Window":
        return cls(frames=int(round(seconds / HOP_SECONDS)), batch=batch)

    @classmethod
    def from_config(cls, config: dict) -> "Window":
        return cls(frames=int(config.get("frames", DEFAULT_FRAMES)), batch=int(config.get("batch", DEFAULT_BATCH)))
