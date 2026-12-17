"""Organ coupling matrix derived from the SOFAE graph.

The organ-to-organ block of the temporal-precedence relation is normalised by
column, so that entry (j, k) is the share of the inflow into organ k that comes
from organ j. The model multiplies the current organ dysfunction by this matrix
to obtain the coupling bias of each downstream organ (manuscript Eq. 14).
"""
from __future__ import annotations

import numpy as np

from ...constants import N_ORGANS


def coupling_matrix(precedence: np.ndarray) -> np.ndarray:
    """Column-normalise the 6 x 6 organ block of the precedence matrix."""
    precedence = np.asarray(precedence)
    if (precedence.ndim != 2 or precedence.shape[0] != precedence.shape[1]
            or precedence.shape[0] < N_ORGANS):
        raise ValueError("precedence must be a square matrix containing all organ nodes")
    prec = precedence[:N_ORGANS, :N_ORGANS].astype("float32")
    if not np.isfinite(prec).all() or np.any(prec < 0):
        raise ValueError("organ precedence weights must be finite and non-negative")
    with np.errstate(over="ignore"):
        totals = prec.sum(0, keepdims=True) + 1e-8
    if not np.isfinite(totals).all():
        return (prec.astype(np.float64) / (prec.sum(0, keepdims=True, dtype=np.float64) + 1e-8)).astype(np.float32)
    return prec / totals
