"""Purged walk-forward splits.

Labels span `horizon+1` days, so a training row on day t "sees" returns up to
t+h+1. Without a gap between the end of training and the start of testing, that
information leaks into the test period and inflates every metric. `gap` removes it.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np


def walk_forward_splits(dates, min_train: int, test: int, gap: int, min_test: int = 20,
                        max_train: int | None = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    d = np.asarray(sorted(set(dates)))
    n, i = len(d), min_train + gap
    while n - i >= min_test:
        j = min(i + test, n)
        end = i - gap
        start = 0 if max_train is None else max(0, end - max_train)   # rolling window if max_train set
        yield d[start:end], d[i:j]
        i = j
