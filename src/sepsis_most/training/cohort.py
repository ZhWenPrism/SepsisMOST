"""Cohort tensors and NumPy archive loading."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from ..archive import require_unique_arrays
from .standardisation import _check_feature_dtypes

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
        require_unique_arrays(temporal)
        require_unique_arrays(static)
        X, S = temporal["X"], static["S"]
        _check_feature_dtypes(X, S)
        if X.ndim != 3 or S.ndim != 2 or len(X) != len(S):
            raise ValueError("temporal and static features must have aligned rows")
        _check_stay_alignment(temporal, static, len(X))
    return X, S


def load_cohort(temporal_path, static_path) -> CohortTensors:
    """Load the temporal tensor with labels and the static matrix."""
    with np.load(Path(temporal_path), allow_pickle=False) as z, np.load(Path(static_path), allow_pickle=False) as s:
        require_unique_arrays(z)
        require_unique_arrays(s)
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
        raw_edges = z["bin_edges"]
        if raw_edges.dtype.kind not in "biuf":
            raise ValueError("bin_edges must contain real numeric values")
        edges = raw_edges.astype(float)
        if (edges.ndim != 1 or not edges.size or not np.isfinite(edges).all()
                or (edges <= 0).any() or (np.diff(edges) <= 0).any()):
            raise ValueError("bin_edges must be finite, positive and strictly increasing")
        labels = {key: z[key] for key in TEMPORAL_LABEL_KEYS}
        for key in TEMPORAL_LABEL_KEYS:
            values = labels[key]
            if values.dtype.kind not in "biuf":
                raise ValueError(f"{key} must contain real numeric values")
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

