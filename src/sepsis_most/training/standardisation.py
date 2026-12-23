"""Training-fitted feature standardisation and frozen scoring transforms."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..constants import N_RAW_CHANNELS


def _check_feature_dtypes(X, S) -> None:
    if X.dtype.kind not in "iuf" or S.dtype.kind not in "iuf":
        raise ValueError("X and S must contain real numeric features")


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

    def _inputs(self, X, S):
        X, S = np.asarray(X), np.asarray(S)
        _check_feature_dtypes(X, S)
        if (X.ndim != 3 or S.ndim != 2 or len(X) != len(S) or not X.shape[1]
                or X.shape[2] != len(self.mu) or S.shape[1] != len(self.smu)):
            raise ValueError("standardisation inputs must be aligned temporal and static matrices with fitted widths")
        X = X.astype(np.result_type(X.dtype, self.mu.dtype, self.sd.dtype, np.float32), copy=False)
        S = S.astype(np.result_type(S.dtype, self.smu.dtype, self.ssd.dtype, np.float32), copy=False)
        return X, S

    def transform(self, X, S):
        """Standardise development data."""
        X, S = self._inputs(X, S)
        return (X - self.mu) / self.sd, (S - self.smu) / self.ssd

    def transform_for_scoring(self, X, S):
        """Standardise data scored by a frozen model.

        A missing static value is replaced with the training mean, and any
        non-finite standardised value is set to 0 (the training mean).
        """
        X, S = self._inputs(X, S)
        S = np.where(np.isnan(S), self.smu, S)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            Xn, Sn = self.transform(X, S)
            Xn, Sn = Xn.astype(np.float32), Sn.astype(np.float32)
        return (np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num(Sn, nan=0.0, posinf=0.0, neginf=0.0))
