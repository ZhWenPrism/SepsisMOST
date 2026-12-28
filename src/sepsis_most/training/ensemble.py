"""Frozen Sepsis-MOST model: trained networks, standardisation and SOFAE graph.

The networks trained with the configured seeds share the same graph and the
same standardisation. Their organ CIFs and adverse-event probabilities are
averaged at prediction time. The checkpoint stores only tensors and plain
Python values and can be loaded with ``torch.load(weights_only=True)``.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from numbers import Integral
from typing import Optional

import numpy as np
import torch

from ..constants import N_ORGANS, ADVERSE_EVENTS
from .calibration import isotonic_apply
from .config import TrainingConfig
from .data import Standardiser, _check_feature_dtypes
from .trainer import build_model
from .prediction import _MemberMean

CHECKPOINT_FORMAT = "sepsis-most/1"


class SepsisMOSTEnsemble:
    def __init__(self, members, standardiser: Standardiser, organ_embeddings, coupling,
                 bin_edges, config: TrainingConfig, isotonic: Optional[list] = None):
        self.members = list(members)
        if not self.members:
            raise ValueError("the ensemble must contain at least one member")
        self.standardiser = Standardiser(**{
            name: np.array(getattr(standardiser, name), copy=True) for name in ("mu", "sd", "smu", "ssd")})
        for name, values in (("organ_embeddings", organ_embeddings), ("coupling", coupling),
                             ("bin_edges", bin_edges)):
            if np.asarray(values).dtype.kind not in "biuf":
                raise ValueError(f"{name} must contain real numeric values")
        self.organ_embeddings = np.array(organ_embeddings, dtype=np.float32, copy=True)
        self.coupling = np.array(coupling, dtype=np.float32, copy=True)
        self.bin_edges = np.array(bin_edges, dtype=float, copy=True)
        if (self.organ_embeddings.ndim != 2 or self.organ_embeddings.shape[0] != N_ORGANS
                or not self.organ_embeddings.shape[1] or not np.isfinite(self.organ_embeddings).all()
                or self.coupling.shape != (N_ORGANS, N_ORGANS) or not np.isfinite(self.coupling).all()):
            raise ValueError("frozen graph arrays must be finite and align with the six organ systems")
        if (self.bin_edges.ndim != 1 or not self.bin_edges.size or not np.isfinite(self.bin_edges).all()
                or np.any(self.bin_edges <= 0) or np.any(np.diff(self.bin_edges) <= 0)):
            raise ValueError("bin_edges must be finite positive strictly increasing time boundaries")
        if any(getattr(member, "n_bins", len(self.bin_edges)) != len(self.bin_edges) for member in self.members):
            raise ValueError("bin_edges must align with every ensemble member")
        self.config = TrainingConfig.from_dict(config.to_dict())
        self.isotonic = None if isotonic is None else [
            (np.array(x, copy=True), np.array(y, copy=True)) for x, y in isotonic]
        if self.isotonic is not None:
            self._validate_isotonic()

    def _validate_isotonic(self):
        if len(self.isotonic) != N_ORGANS:
            raise ValueError("isotonic calibration requires one map per organ")
        for knots_x, knots_y in self.isotonic:
            isotonic_apply(knots_x, knots_y, np.empty(0))
            if np.any(knots_y < 0) or np.any(knots_y > 1):
                raise ValueError("isotonic calibration outputs must be probabilities in [0, 1]")

    @torch.no_grad()
    def predict(self, X, S, batch_size: int = 512, device: str = "cpu", calibrated: bool = False):
        """Score raw (unstandardised) inputs.

        Returns a dictionary with ``cif`` (N, 6, K), the cause-specific CIF of
        each organ at the end of each bin, and ``event_prob`` (N, 3), the 7-day
        probabilities of ICU death, septic shock and MODS. With
        ``calibrated=True`` and fitted isotonic maps, ``cif_7d_calibrated``
        (N, 6) is added.
        """
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        X, S = np.asarray(X), np.asarray(S)
        _check_feature_dtypes(X, S)
        if (X.ndim != 3 or S.ndim != 2 or len(X) != len(S) or not X.shape[1]
                or X.shape[2] != len(self.standardiser.mu) or S.shape[1] != len(self.standardiser.smu)):
            raise ValueError("inputs must be aligned temporal and static matrices with the fitted feature widths")
        if calibrated and self.isotonic is None:
            raise ValueError("no isotonic maps were fitted for this model")
        if calibrated:
            self._validate_isotonic()
        if not len(X):
            out = {"cif": np.empty((0, N_ORGANS, len(self.bin_edges)), dtype=np.float32),
                   "event_prob": np.empty((0, len(ADVERSE_EVENTS)), dtype=np.float32)}
            if calibrated:
                out["cif_7d_calibrated"] = np.empty((0, N_ORGANS), dtype=float)
            return out
        for model in self.members:
            model.to(device).eval()
        out = None
        for a in range(0, len(X), batch_size):
            Xn, Sn = self.standardiser.transform_for_scoring(
                np.asarray(X[a:a + batch_size], np.float32),
                np.asarray(S[a:a + batch_size], np.float32))
            xb = torch.as_tensor(Xn, dtype=torch.float32, device=device)
            sb = torch.as_tensor(Sn, dtype=torch.float32, device=device)
            cif_mean, prob_mean = _MemberMean(), _MemberMean()
            for model in self.members:
                cif, prob = model.predict(xb, sb)
                if cif.dtype in (torch.float16, torch.bfloat16):
                    cif = cif.float()
                if prob.dtype in (torch.float16, torch.bfloat16):
                    prob = prob.float()
                cif, prob = cif.cpu().numpy(), prob.cpu().numpy()
                if (cif.dtype.kind not in "biuf" or prob.dtype.kind not in "biuf"
                        or cif.shape != (len(xb), N_ORGANS, len(self.bin_edges))
                        or prob.shape != (len(xb), len(ADVERSE_EVENTS))
                        or not np.isfinite(cif).all() or not np.isfinite(prob).all()):
                    raise ValueError("member predictions must be finite and align with batch rows, organs and bins")
                tolerance = 1e-6
                if (np.any(cif < -tolerance) or np.any(cif > 1 + tolerance)
                        or np.any(cif[..., 1:] < cif[..., :-1] - tolerance)
                        or np.any(prob < -tolerance) or np.any(prob > 1 + tolerance)):
                    raise ValueError("member predictions must be probabilities with non-decreasing organ CIFs")
                cif_mean.add(cif)
                prob_mean.add(prob)
            batch_cif, batch_prob = cif_mean.mean(), prob_mean.mean()
            if out is None:
                out = {
                    "cif": np.empty((len(X), *batch_cif.shape[1:]), dtype=batch_cif.dtype),
                    "event_prob": np.empty((len(X), *batch_prob.shape[1:]), dtype=batch_prob.dtype),
                }
            out["cif"][a:a + len(xb)] = batch_cif
            out["event_prob"][a:a + len(xb)] = batch_prob
        if calibrated:
            out["cif_7d_calibrated"] = np.stack(
                [isotonic_apply(kx, ky, out["cif"][:, k, -1]) for k, (kx, ky) in enumerate(self.isotonic)], 1)
        return out

    def save(self, path) -> None:
        st = self.standardiser
        state = {
            "format": CHECKPOINT_FORMAT,
            "config": self.config.to_dict(),
            "states": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.members],
            "n_features": int(st.mu.shape[0]), "n_static": int(st.smu.shape[0]),
            "standardiser": {k: torch.from_numpy(np.asarray(getattr(st, k)))
                             for k in ("mu", "sd", "smu", "ssd")},
            "organ_embeddings": torch.from_numpy(self.organ_embeddings),
            "coupling": torch.from_numpy(self.coupling),
            "bin_edges": torch.from_numpy(self.bin_edges),
            "isotonic": None if self.isotonic is None else
            [(torch.from_numpy(np.asarray(kx)), torch.from_numpy(np.asarray(ky))) for kx, ky in self.isotonic],
        }
        path = Path(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                             suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
            torch.save(state, temporary)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "SepsisMOSTEnsemble":
        ck = torch.load(Path(path), map_location="cpu", weights_only=True)
        if ck.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"unsupported checkpoint format: {ck.get('format')}")
        cfg = TrainingConfig.from_dict(ck["config"])
        st = Standardiser(**{k: v.numpy() for k, v in ck["standardiser"].items()})
        emb, coup, edges = ck["organ_embeddings"].numpy(), ck["coupling"].numpy(), ck["bin_edges"].numpy()
        members = []
        for state in ck["states"]:
            model = build_model(ck["n_features"], ck["n_static"], len(edges), emb, coup, cfg)
            model.load_state_dict(state)
            members.append(model.to(device).eval())
        iso = None if ck["isotonic"] is None else [(kx.numpy(), ky.numpy()) for kx, ky in ck["isotonic"]]
        return cls(members, st, emb, coup, edges, cfg, iso)
