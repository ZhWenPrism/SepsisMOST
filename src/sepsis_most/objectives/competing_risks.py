"""Discrete-time competing-risks negative log likelihood (manuscript Eq. 19).

For a patient at risk for organ k whose event or censoring falls in bin b with
cause c (0 = organ failure, 1 = ICU death before failure, -1 = censored), the
log likelihood is the log survival over the bins before b plus

* log P(cause c in bin b) for an observed event, or
* log P(survive bin b) for a censored patient.

Patients not at risk for the organ at the time of prediction are masked.
"""
from __future__ import annotations

import torch

from ..model.heads.competing_risk import _log_decode


def cr_nll(logits, cause, ebin, atrisk):
    """Mean negative log likelihood over the patients at risk for one organ.

    logits: (B, K, 3); cause: (B,) in {0, 1, -1}; ebin: (B,) bin index; atrisk: (B,) mask.
    """
    if (not isinstance(atrisk, torch.Tensor) or tuple(atrisk.shape) != (logits.shape[0],)
            or atrisk.is_complex() or not torch.isfinite(atrisk).all()
            or ((atrisk != 0) & (atrisk != 1)).any()):
        raise ValueError("atrisk must be an aligned binary mask")
    if any(not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(atrisk.shape)
           for value in (cause, ebin)):
        raise ValueError("cause and ebin must align with the at-risk mask")
    m = atrisk.bool()
    if m.sum() == 0:
        return logits.reshape(-1)[:0].sum()
    active_cause, active_bin = cause[m], ebin[m]
    if (active_cause.is_complex() or not torch.isfinite(active_cause).all()
            or ((active_cause != -1) & (active_cause != 0) & (active_cause != 1)).any()):
        raise ValueError("active cause values must be -1, 0 or 1")
    if (active_bin.is_complex() or not torch.isfinite(active_bin).all()
            or ((active_bin < 0) | (active_bin >= logits.shape[1])
                | (active_bin != active_bin.long())).any()):
        raise ValueError("active ebin values must index an available time bin")
    log_pr, logs, pre = _log_decode(logits[m])
    cz, bz = cause[m], ebin[m]
    ar = torch.arange(int(m.sum()), device=logits.device)
    ev = cz >= 0
    ll = pre[ar, bz].clone()                                   # survived up to the event bin
    ll = torch.where(ev, ll + log_pr[ar, bz, cz.clamp(min=0)],
                     pre[ar, bz] + logs[ar, bz])               # censored: survived the last bin
    return -ll.mean()
