"""Combine overlapping action chunks in order of prediction time."""
from collections import deque

import numpy as np

from .features import finite_array

DEFAULT_ENSEMBLE_M = 0.1


def nonnegative_ensemble_m(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError("ensemble_m must be finite and nonnegative")
    return value


class TemporalEnsembler:
    """One update per actual control step; oldest covering prediction gets i=0.

    Retain at most H chunks, independently of trial duration. Zero-valued
    actions are valid predictions, not a marker for unfilled buffer entries.
    Create a fresh instance for each trial to clear the prediction history.
    """
    def __init__(self, horizon, m=DEFAULT_ENSEMBLE_M):
        if not isinstance(horizon, (int, np.integer)) or horizon <= 0:
            raise ValueError("Ensemble horizon must be a positive integer")
        self.horizon = int(horizon)
        self.m = nonnegative_ensemble_m(m)
        self._chunks = deque(maxlen=self.horizon)
        self._step = 0

    def update(self, chunk):
        chunk = finite_array(chunk, (self.horizon, 7), "predicted action chunk").copy()
        step = self._step
        self._chunks.append((step, chunk))
        starts = [start for start, _ in self._chunks]
        candidates = np.stack([actions[step - start] for start, actions in self._chunks])
        # For very large finite m, newer weights may safely underflow to zero;
        # the oldest always has weight one before normalization.
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-self.m * np.arange(len(starts), dtype=np.float64))
        weights /= weights.sum()
        command = finite_array((candidates * weights[:, None]).sum(axis=0), (7,), "ensemble command")
        self._step += 1
        return command, {"ensemble_source_steps": starts, "ensemble_weights": weights.tolist()}
