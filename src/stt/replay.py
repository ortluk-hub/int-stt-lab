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

A replay batch is a whole fixed window of features, so the pool must not be
materialised: pass a zero-argument factory and it is called again for each pass,
which also reshuffles it.  A list is cycled as before.
"""

from __future__ import annotations

import itertools
from typing import Callable, Iterable, Iterator


def _endless(source) -> Iterator:
    """Cycle a finite pool, or call a factory again for each fresh pass."""
    if callable(source):
        produced = 0
        while True:
            for item in source():
                produced += 1
                yield item
            if produced == 0:
                raise ValueError("replay source produced no batches")
    else:
        yield from itertools.cycle(source)


def mix_replay(primary: Iterable, replay: Iterable | Callable[[], Iterable], ratio: float) -> Iterator:
    """Yield ``primary`` batches with replay batches interleaved at ``ratio``.

    ``ratio`` is the fraction of yielded batches that come from ``replay``.  A
    ratio of 0.2 emits one replay batch for every four primary batches.  The
    replay source is cycled, so a small replay pool covers the whole fine-tune.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"replay ratio must be in (0, 1), got {ratio!r}")

    if callable(replay):
        source = _endless(replay)
    else:
        pool = list(replay) if not isinstance(replay, (list, tuple)) else replay
        if not pool:
            raise ValueError("replay pool is empty; nothing to mix in")
        source = _endless(pool)

    pending = 0.0
    step = 1.0 - ratio

    for batch in primary:
        yield batch
        pending += ratio
        while pending >= step - 1e-12:
            pending -= step
            yield next(source)
