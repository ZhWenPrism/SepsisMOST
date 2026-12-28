"""Frozen-ensemble checkpoint serialization and reconstruction."""
from __future__ import annotations
import tempfile
from pathlib import Path
import numpy as np
import torch
from .config import TrainingConfig
from .standardisation import Standardiser

def save_ensemble(ensemble, path, *, format_name) -> None:
    st = ensemble.standardiser
    state = {
        "format": format_name,
        "config": ensemble.config.to_dict(),
        "states": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in ensemble.members],
        "n_features": int(st.mu.shape[0]), "n_static": int(st.smu.shape[0]),
        "standardiser": {k: torch.from_numpy(np.asarray(getattr(st, k)))
                         for k in ("mu", "sd", "smu", "ssd")},
        "organ_embeddings": torch.from_numpy(ensemble.organ_embeddings),
        "coupling": torch.from_numpy(ensemble.coupling),
        "bin_edges": torch.from_numpy(ensemble.bin_edges),
        "isotonic": None if ensemble.isotonic is None else
        [(torch.from_numpy(np.asarray(kx)), torch.from_numpy(np.asarray(ky))) for kx, ky in ensemble.isotonic],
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


def load_ensemble(path, device, *, ensemble_type, model_factory, format_name):
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    if ck.get("format") != format_name:
        raise ValueError(f"unsupported checkpoint format: {ck.get('format')}")
    cfg = TrainingConfig.from_dict(ck["config"])
    st = Standardiser(**{k: v.numpy() for k, v in ck["standardiser"].items()})
    emb, coup, edges = ck["organ_embeddings"].numpy(), ck["coupling"].numpy(), ck["bin_edges"].numpy()
    members = []
    for state in ck["states"]:
        model = model_factory(ck["n_features"], ck["n_static"], len(edges), emb, coup, cfg)
        model.load_state_dict(state)
        members.append(model.to(device).eval())
    iso = None if ck["isotonic"] is None else [(kx.numpy(), ky.numpy()) for kx, ky in ck["isotonic"]]
    return ensemble_type(members, st, emb, coup, edges, cfg, iso)

