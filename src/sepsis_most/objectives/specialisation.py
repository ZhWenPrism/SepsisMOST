"""Expert specialisation loss (manuscript Eq. 23).

The target distribution softmax(tau * sev) puts most weight on the organ systems
with the highest mean SOFA-2 domain score in the observation window. The loss is
KL(target || route), where route is the mean routing distribution of the
patient over the window; it aligns expert k with organ k.
"""
from __future__ import annotations

from math import isfinite
from numbers import Real

import torch
import torch.nn.functional as F

from ..constants import N_ORGANS


def specialisation_loss(route, sofa_mean, tau: float = 2.0):
    """route: (B, 6) mean routing probabilities; sofa_mean: (B, 6) mean SOFA-2 domain scores."""
    if isinstance(tau, bool) or not isinstance(tau, Real) or not isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    if (not isinstance(route, torch.Tensor) or not isinstance(sofa_mean, torch.Tensor)
            or route.ndim != 2 or route.shape[1] != N_ORGANS or sofa_mean.shape != route.shape
            or not route.is_floating_point() or not sofa_mean.is_floating_point()
            or not torch.isfinite(route).all() or not torch.isfinite(sofa_mean).all()):
        raise ValueError("route and sofa_mean must be aligned finite real organ matrices")
    if ((route < 0).any() or (route > 1).any()
            or not torch.allclose(route.float().sum(-1), torch.ones(route.shape[0], device=route.device), atol=max(1e-6, torch.finfo(route.dtype).eps), rtol=0)):
        raise ValueError("route must contain normalized organ probabilities")
    if route.dtype in (torch.float16, torch.bfloat16):
        route = route.float()
    if sofa_mean.dtype in (torch.float16, torch.bfloat16):
        sofa_mean = sofa_mean.float()
    target = F.softmax(sofa_mean * tau, dim=-1)
    return F.kl_div(route.clamp_min(1e-8).log(), target, reduction="batchmean")
