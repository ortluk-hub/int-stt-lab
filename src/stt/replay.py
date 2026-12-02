"""Pretrain replay during the QAT fine-tune.

Fake-quant adaptation needs acoustic diversity.  A fine-tune corpus of car
recordings, addresses and media-control phrases is narrow, so calibrating the
observers on it alone reproduces post-training-quantisation quality -- the exact
failure this project exists to avoid.

Mixing a fraction of pretrain batches back in widens the calibration signal and
limits forgetting of general English, which matters because the fine-tune
domain is much narrower than the pretrain one.

The interleave is deterministic rather than random so the replay ratio is
something a test can assert on.
"""

from __future__ import annotations

import itertools
from typing import Iterable, Iterator


def mix_replay(primary: Iterable, replay: Iterable, ratio: float) -> Iterator:
    """Yield ``primary`` batches with replay batches interleaved at ``ratio``.

    ``ratio`` is the fraction of yielded batches that come from ``replay``.  A
    ratio of 0.2 emits one replay batch for every four primary batches.  The
    replay source is cycled, so a small replay pool covers the whole fine-tune.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"replay ratio must be in (0, 1), got {ratio!r}")

    pool = list(replay) if not isinstance(replay, (list, tuple)) else replay
    if not pool:
        raise ValueError("replay pool is empty; nothing to mix in")

    replay_cycle = itertools.cycle(pool)
    pending = 0.0
    step = 1.0 - ratio

    for batch in primary:
        yield batch
        pending += ratio
        while pending >= step - 1e-12:
            pending -= step
            yield next(replay_cycle)
