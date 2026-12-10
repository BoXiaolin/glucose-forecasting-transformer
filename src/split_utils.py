"""Standalone chronological row splits; see README for the explicit policy.

This implementation is independent of the original experiment helper. It does
not claim equivalence to historical splits.
"""
from __future__ import annotations

import math
import operator
import numpy as np


def splits(n, fit_frac=0.70, val_frac=0.15, embargo=3, merge_val=False):
    """Return train, validation, test int64 indices with row-count embargoes."""
    n = operator.index(n)
    embargo = operator.index(embargo)
    if n < 0 or embargo < 0:
        raise ValueError("n and embargo must be nonnegative integers")
    if not (math.isfinite(fit_frac) and math.isfinite(val_frac)
            and 0 <= fit_frac <= 1 and 0 <= val_frac <= 1
            and fit_frac + val_frac <= 1):
        raise ValueError("fractions must be finite, nonnegative and sum to <= 1")
    a = math.floor(n * fit_frac)
    b = math.floor(n * (fit_frac + val_frac))
    train = np.arange(b if merge_val else a, dtype=np.int64)
    val = (np.empty(0, dtype=np.int64) if merge_val else
           np.arange(min(a + embargo, b), b, dtype=np.int64))
    test = np.arange(min(b + embargo, n), n, dtype=np.int64)
    return train, val, test
