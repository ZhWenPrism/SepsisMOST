"""Discrete-time multinomial competing-risks decoding (manuscript Eqs. 15-16).

Within each of the K time bins an organ head gives a distribution over three
mutually exclusive states: failure of the organ, ICU death before failure, and
survival free of both. The probability of remaining free of both up to the
start of a bin is the product of the survival probabilities of the earlier
bins, and the cumulative incidence function (CIF) of organ failure adds up the
failure probability of each bin weighted by the survival before it. Failure and
death share one distribution, so their CIFs together cannot exceed one.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _log_decode(logits):
    if (not isinstance(logits, torch.Tensor) or logits.ndim < 2
            or logits.shape[-1] != 3 or logits.shape[-2] < 1 or not logits.is_floating_point()):
        raise ValueError("competing-risk logits must have shape (*, K, 3) with K positive and real floating values")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    log_pr = F.log_softmax(logits, dim=-1)
    logs = log_pr[..., 2]
    pre = torch.cat([torch.zeros_like(logs[..., :1]),
                     torch.cumsum(logs, -1)[..., :-1]], -1)
    return log_pr, logs, pre


def cr_decode(logits):
    """logits (*, K, 3) -> state probabilities, log P(survive bin), log S before bin."""
    log_pr, logs, pre = _log_decode(logits)
    return log_pr.exp(), logs, pre


def cumulative_incidence(logits):
    """Cause-specific CIF of organ failure at the end of each bin, (*, K)."""
    pr, _, pre = cr_decode(logits)
    return torch.cumsum(torch.exp(pre) * pr[..., 0], -1)
