"""Validated NumPy archives for frozen SOFAE graphs."""
from __future__ import annotations
import tempfile
from pathlib import Path
import numpy as np
from ..archive import require_unique_arrays
from ..constants import GRAPH_NODES
from .relations import RelationMatrices

def save_graph(graph, path) -> None:
    path = Path(path)
    r = graph.relations
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(
                stream, nodes=np.array(graph.nodes), embeddings=graph.embeddings,
                singular_values=graph.singular_values, min_support=np.array(graph.min_support),
                R_prec=r.precedence, R_co=r.cooccurrence, R_tr=r.trigger,
                S_prec=r.support_precedence, S_co=r.support_cooccurrence, S_tr=r.support_trigger,
                counts=r.counts)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_graph(path):
    with np.load(Path(path), allow_pickle=False) as z:
        require_unique_arrays(z)
        nodes = tuple(str(n) for n in z["nodes"])
        if nodes != GRAPH_NODES:
            raise ValueError("graph archive must preserve the canonical SOFAE node order")
        n = len(nodes)
        blocks = {name: z[name] for name in ("R_prec", "R_co", "R_tr", "S_prec", "S_co", "S_tr")}
        embeddings, counts = z["embeddings"], z["counts"]
        if (any(block.shape != (n, n) for block in blocks.values()) or counts.shape != (n,)
                or embeddings.ndim != 2 or embeddings.shape[0] != n or not embeddings.shape[1]):
            raise ValueError("graph archive arrays must align with the SOFAE nodes")
        def real(array):
            return array.dtype.kind in "fiu" and np.isfinite(array).all()
        if any(not real(block) for block in blocks.values()) or not real(counts):
            raise ValueError("graph archive relations and counts must be finite real arrays")
        for name in ("R_prec", "R_co", "R_tr"):
            if ((blocks[name] < 0) | (blocks[name] > 1)).any():
                raise ValueError("graph archive relation weights must lie between zero and one")
        for array in (counts, blocks["S_prec"], blocks["S_co"], blocks["S_tr"]):
            if (array < 0).any() or (array != np.floor(array)).any():
                raise ValueError("graph archive support counts must be non-negative integers")
        if (not real(embeddings)
                or (np.abs(embeddings) > np.finfo(np.float32).max).any()):
            raise ValueError("graph archive embeddings must be finite real float32-compatible values")
        singular_values, min_support = z["singular_values"], z["min_support"]
        if (singular_values.shape != (n,) or not real(singular_values)
                or (singular_values < 0).any()):
            raise ValueError("graph archive singular values must be a finite non-negative vector")
        if min_support.shape != () or min_support.dtype.kind not in "iu" or min_support < 0:
            raise ValueError("graph archive min_support must be a non-negative integer scalar")
        relations = RelationMatrices(
            precedence=blocks["R_prec"], cooccurrence=blocks["R_co"], trigger=blocks["R_tr"],
            support_precedence=blocks["S_prec"], support_cooccurrence=blocks["S_co"],
            support_trigger=blocks["S_tr"], counts=counts)
        return dict(relations=relations, embeddings=embeddings, singular_values=singular_values,
                   min_support=int(min_support), nodes=nodes)

