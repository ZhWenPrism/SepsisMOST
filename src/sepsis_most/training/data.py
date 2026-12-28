"""Model inputs, data split and standardisation.

The input files are described in docs/DATA_FORMAT.md. Standardisation
parameters are estimated on the training split only and applied unchanged to
the validation, internal test and external data.
"""
from __future__ import annotations


import numpy as np

from .standardisation import Standardiser, _check_feature_dtypes
from .cohort import (CohortTensors, TEMPORAL_LABEL_KEYS, _check_stay_alignment,
                     load_cohort, load_scoring_inputs)


def validate_split_indices(n_rows, train, val, test=None):
    """Validate disjoint row partitions; a supplied test partition requires full coverage."""
    parts = {"train": train, "val": val}
    if test is not None:
        parts["test"] = test
    clean = []
    for name, values in parts.items():
        ids = np.asarray(values)
        if ids.ndim != 1 or (not ids.size and name != "test"):
            raise ValueError(f"split {name} must be a non-empty one-dimensional index array")
        if ids.size and (ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= n_rows).any()):
            raise ValueError(f"split {name} must contain integer row indices in [0, {n_rows})")
        clean.append(ids.astype(np.int64))
    combined = np.concatenate(clean)
    if len(np.unique(combined)) != len(combined):
        raise ValueError("split partitions contain duplicate or overlapping row indices")
    if test is not None and len(combined) != n_rows:
        raise ValueError("split partitions must cover every cohort row exactly once")
    return tuple(clean)


def stratified_split(death, seed: int = 42, fractions=(0.70, 0.15, 0.15)):
    """Random split into training, validation and internal test rows, stratified by ICU death."""
    death = np.asarray(death)
    if death.ndim != 1 or not np.isin(death, (0, 1)).all():
        raise ValueError("death must be a one-dimensional binary outcome vector")
    fractions = np.asarray(fractions, dtype=float)
    if (fractions.shape != (3,) or not np.isfinite(fractions).all()
            or (fractions < 0).any() or (fractions > 1).any()
            or not np.isclose(fractions.sum(), 1.0, rtol=0, atol=1e-8)):
        raise ValueError("split fractions must be three non-negative values summing to one")
    rng = np.random.default_rng(seed)
    idx = np.arange(len(death))
    cut_train, cut_val = fractions[0], round(fractions[0] + fractions[1], 10)
    tr, va, te = [], [], []
    for cls in (0, 1):
        c = idx[death == cls]
        rng.shuffle(c)
        n1, n2 = int(cut_train * len(c)), int(cut_val * len(c))
        tr += list(c[:n1])
        va += list(c[n1:n2])
        te += list(c[n2:])
    return np.array(tr, dtype=np.int64), np.array(va, dtype=np.int64), np.array(te, dtype=np.int64)
