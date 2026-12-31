"""Ranking loss as in DeepHit (manuscript Eq. 21).

For each organ, every patient i with an observed failure is paired with every
at-risk patient j whose event or censoring time is later, and the loss
exp(-(F_i - F_j) / sigma) on the 7-day CIF encourages earlier events to receive
a higher predicted risk. The loss is averaged over the comparable pairs of each
organ and then over the organs that have at least one event in the batch.
"""
from __future__ import annotations

from math import isfinite
from numbers import Real

import torch

from ..constants import N_ORGANS


def ranking_loss(cif_h, etime, evt, atrisk, sigma: float = 0.1):
    """cif_h: (B, 6) CIF at the horizon; etime, evt, atrisk: (B, 6)."""
    if isinstance(sigma, bool) or not isinstance(sigma, Real) or not isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if cif_h.dtype in (torch.float16, torch.bfloat16):
        cif_h = cif_h.float()
    loss = cif_h.reshape(-1)[:0].sum()
    cnt = 0
    for k in range(N_ORGANS):
        m = atrisk[:, k].bool()
        e = evt[:, k].bool() & m
        if e.sum() == 0 or m.sum() < 2:
            continue
        r, t = cif_h[:, k], etime[:, k]
        ei = torch.where(e)[0]
        rj, tj = r[m].unsqueeze(0), t[m].unsqueeze(0)
        numerator = r.new_zeros((), dtype=torch.promote_types(r.dtype, torch.float32))
        pairs = t.new_zeros((), dtype=torch.long)
        for indices in ei.split(256):
            ri, ti = r[indices].unsqueeze(1), t[indices].unsqueeze(1)
            comparable = tj > ti
            diff = (ri - rj)[comparable]
            numerator = numerator + torch.exp(-diff / sigma).sum(dtype=numerator.dtype)
            pairs = pairs + comparable.sum()
        loss = loss + numerator / pairs.clamp(min=1)
        cnt += 1
    return loss / max(cnt, 1)
