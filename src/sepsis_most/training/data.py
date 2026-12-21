"""Model inputs, data split and standardisation.

The input files are described in docs/DATA_FORMAT.md. Standardisation
parameters are estimated on the training split only and applied unchanged to
the validation, internal test and external data.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

from ..constants import N_RAW_CHANNELS

TEMPORAL_LABEL_KEYS = ("atrisk", "cause", "ebin", "evt", "etime", "death_h", "shock_h", "mods_h")


@dataclass
class CohortTensors:
    """Inputs and labels of one cohort."""

    X: np.ndarray            # (N, T, F) float32 hourly temporal tensor
    S: np.ndarray            # (N, P) float32 static vector
    atrisk: np.ndarray       # (N, 6) int64, 1 = at risk for the organ at the time of prediction
    cause: np.ndarray        # (N, 6) int64, 0 = organ failure, 1 = ICU death first, -1 = censored
    ebin: np.ndarray         # (N, 6) int64, bin of the event or censoring time
    evt: np.ndarray          # (N, 6) int64, 1 = organ failure observed
    etime: np.ndarray        # (N, 6) float32, hours from the time of prediction
    events: np.ndarray       # (N, 3) int64, ICU death, septic shock, MODS within 7 days
    bin_edges: np.ndarray    # (K,) right-closed bin edges in hours

    @property
    def n_bins(self) -> int:
        return int(len(self.bin_edges))


def _check_feature_dtypes(X, S) -> None:
    if X.dtype.kind not in "iuf" or S.dtype.kind not in "iuf":
        raise ValueError("X and S must contain real numeric features")


def _check_stay_alignment(temporal, static, n: int) -> None:
    if "stay_id" in temporal.files and "stay_id" in static.files:
        left, right = temporal["stay_id"], static["stay_id"]
        if left.shape != (n,) or right.shape != (n,):
            raise ValueError("stay_id must have one entry per row")
        if not np.array_equal(left, right):
            raise ValueError("temporal and static files are not aligned by row")


def load_scoring_inputs(temporal_path, static_path) -> tuple[np.ndarray, np.ndarray]:
    """Read temporal and static features without requiring outcome labels."""
    with np.load(Path(temporal_path), allow_pickle=False) as temporal, np.load(Path(static_path), allow_pickle=False) as static:
        X, S = temporal["X"], static["S"]
        _check_feature_dtypes(X, S)
        if X.ndim != 3 or S.ndim != 2 or len(X) != len(S):
            raise ValueError("temporal and static features must have aligned rows")
        _check_stay_alignment(temporal, static, len(X))
    return X, S


def load_cohort(temporal_path, static_path) -> CohortTensors:
    """Load the temporal tensor with labels and the static matrix."""
    with np.load(Path(temporal_path), allow_pickle=False) as z, np.load(Path(static_path), allow_pickle=False) as s:
        missing = [k for k in ("X", "bin_edges") + TEMPORAL_LABEL_KEYS if k not in z.files]
        if missing or "S" not in s.files:
            raise KeyError(f"missing arrays: {missing + ([] if 'S' in s.files else ['S'])}")
        X, S = z["X"], s["S"]
        _check_feature_dtypes(X, S)
        X, S = X.astype(np.float32), S.astype(np.float32)
        if X.ndim != 3 or S.ndim != 2 or not X.size or not S.size:
            raise ValueError("X and S must be non-empty temporal and static matrices")
        n = len(X)
        if n != len(S):
            raise ValueError("temporal and static files have different numbers of rows")
        if not np.isfinite(X).all() or not np.isfinite(S).all():
            raise ValueError("X and S must contain finite training features")
        _check_stay_alignment(z, s, n)
        edges = z["bin_edges"].astype(float)
        if (edges.ndim != 1 or not edges.size or not np.isfinite(edges).all()
                or (edges <= 0).any() or (np.diff(edges) <= 0).any()):
            raise ValueError("bin_edges must be finite, positive and strictly increasing")
        labels = {key: z[key] for key in TEMPORAL_LABEL_KEYS}
        for key in TEMPORAL_LABEL_KEYS:
            values = labels[key]
            expected = (n,) if key in ("death_h", "shock_h", "mods_h") else (n, 6)
            if values.shape != expected:
                raise ValueError(f"{key} must have shape {expected}")
            if key == "etime":
                active = values[labels["atrisk"] == 1]
                if not np.isfinite(active).all() or (active < 0).any():
                    raise ValueError("etime must contain finite non-negative event or censoring times for at-risk outcomes")
                continue
            if key == "ebin":
                valid = np.isin(values, np.arange(len(edges))).all()
            else:
                valid = np.isin(values, (-1, 0, 1) if key == "cause" else (0, 1)).all()
            if not valid:
                raise ValueError(f"{key} contains invalid label codes")
        active = labels["atrisk"] == 1
        if np.any((labels["evt"][active] == 1) != (labels["cause"][active] == 0)):
            raise ValueError("cause and evt must agree for at-risk organ outcomes")
        return CohortTensors(
            X=X, S=S,
            atrisk=labels["atrisk"].astype(np.int64), cause=labels["cause"].astype(np.int64),
            ebin=labels["ebin"].astype(np.int64), evt=labels["evt"].astype(np.int64),
            etime=labels["etime"].astype(np.float32),
            events=np.stack([labels["death_h"], labels["shock_h"], labels["mods_h"]], 1).astype(np.int64),
            bin_edges=edges)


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


@dataclass
class Standardiser:
    """z-score standardisation fitted on the training split.

    The first ``N_RAW_CHANNELS`` temporal channels (SOFA-2 domain scores and
    total SOFA) keep their native scale.
    """

    mu: np.ndarray
    sd: np.ndarray
    smu: np.ndarray
    ssd: np.ndarray

    def __post_init__(self) -> None:
        for mean_name, scale_name in (("mu", "sd"), ("smu", "ssd")):
            mean, scale = np.asarray(getattr(self, mean_name)), np.asarray(getattr(self, scale_name))
            if (mean.ndim != 1 or scale.shape != mean.shape
                    or mean.dtype.kind not in "iuf" or scale.dtype.kind not in "iuf"
                    or not np.isfinite(mean).all() or not np.isfinite(scale).all()
                    or np.any(scale <= 0)):
                raise ValueError(f"{mean_name} and {scale_name} must be aligned finite vectors with positive scales")
            setattr(self, mean_name, mean.copy())
            setattr(self, scale_name, scale.copy())

    @classmethod
    def fit(cls, X, S, train_idx, n_raw: int = N_RAW_CHANNELS) -> "Standardiser":
        X, S = np.asarray(X), np.asarray(S)
        _check_feature_dtypes(X, S)
        if X.ndim != 3 or S.ndim != 2 or len(X) != len(S) or not X.size or not S.size:
            raise ValueError("standardisation requires aligned non-empty temporal and static matrices")
        train_idx = np.asarray(train_idx)
        if (train_idx.ndim != 1 or not train_idx.size or train_idx.dtype.kind not in "iu"
                or (train_idx < 0).any() or (train_idx >= len(X)).any()
                or np.unique(train_idx).size != train_idx.size):
            raise ValueError("train_idx must contain unique in-range integer row indices")
        if not np.isfinite(X[train_idx]).all() or not np.isfinite(S[train_idx]).all():
            raise ValueError("training features must be finite before standardisation")
        if (isinstance(n_raw, (bool, np.bool_)) or not isinstance(n_raw, Integral)
                or not 0 <= n_raw <= X.shape[-1]):
            raise ValueError("n_raw must be an integer between zero and the temporal feature count")
        flat = X[train_idx].reshape(-1, X.shape[-1])
        mu = flat.mean(0, dtype=np.float64).astype(np.result_type(flat.dtype, np.float32))
        sd = (flat.std(0, dtype=np.float64) + 1e-6).astype(np.result_type(flat.dtype, np.float32))
        mu[:n_raw] = 0.0
        sd[:n_raw] = 1.0
        smu = S[train_idx].mean(0, dtype=np.float64).astype(np.result_type(S.dtype, np.float32))
        ssd = (S[train_idx].std(0, dtype=np.float64) + 1e-6).astype(np.result_type(S.dtype, np.float32))
        return cls(mu=mu, sd=sd, smu=smu, ssd=ssd)

    def transform(self, X, S):
        """Standardise development data."""
        return (X - self.mu) / self.sd, (S - self.smu) / self.ssd

    def transform_for_scoring(self, X, S):
        """Standardise data scored by a frozen model.

        A missing static value is replaced with the training mean, and any
        non-finite standardised value is set to 0 (the training mean).
        """
        S = np.where(np.isnan(S), self.smu, S)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            Xn, Sn = self.transform(X, S)
            Xn, Sn = Xn.astype(np.float32), Sn.astype(np.float32)
        return (np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num(Sn, nan=0.0, posinf=0.0, neginf=0.0))
