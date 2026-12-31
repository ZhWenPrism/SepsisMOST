"""Validation CIF construction and cause-specific model-selection scores."""
import numpy as np
import torch

from ..constants import N_ORGANS
from ..model import cumulative_incidence


@torch.no_grad()
def validation_cindex(model, source, batches, data, val_idx, device, *, metric, decode=cumulative_incidence):
    model.eval()
    predictions = []
    for ids in batches:
        rows, x, s = source.features(ids, device)
        logits = model(x, s)["cr_logits"]
        cif = torch.stack([decode(logits[:, organ])[:, -1] for organ in range(N_ORGANS)], 1)
        if (cif.shape != (len(rows), N_ORGANS) or cif.is_complex() or not torch.isfinite(cif).all()):
            raise ValueError("validation predictions must be finite real CIFs aligned with rows and organs")
        predictions.append(cif.cpu().numpy())
    values = np.concatenate(predictions)
    score = metric(values, data.etime[val_idx], data.evt[val_idx], data.atrisk[val_idx])
    if not np.isfinite(score):
        raise ValueError("validation mean C-index is not finite; model selection requires comparable event pairs")
    return score
