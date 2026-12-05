"""Build and freeze the SOFAE graph.

Input: a CSV or Parquet table with one row per patient and the onset time of
each event in the columns

    kidney, respiratory, cardiovascular, brain, haemostasis, liver, sepsis, septic_shock

(empty when the event did not occur). Onset times are either datetimes
(``--datetime``) or hours on a common time axis within each patient. MODS
onset is derived as the second earliest organ failure.

Output: the graph file (.npz) used by ``train_sepsis_most.py`` and its edge
list (.csv).

    python scripts/build/build_sofae_graph.py --onsets onsets.parquet --out sofae_graph.npz
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import tempfile

import pandas as pd

from sepsis_most.constants import ORGANS
from sepsis_most.graph import build_sofae_graph

INPUT_COLUMNS = list(ORGANS) + ["sepsis", "septic_shock"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onsets", required=True, help="CSV or Parquet table of event onset times")
    ap.add_argument("--out", required=True, help="output graph file (.npz)")
    ap.add_argument("--datetime", action="store_true", help="parse onset columns as datetimes")
    ap.add_argument("--min-support", type=int, default=50, help="minimum supporting patients per edge")
    ap.add_argument("--dim", type=int, default=8, help="embedding dimension")
    args = ap.parse_args()

    path = Path(args.onsets)
    out = Path(args.out)
    edge_path = out.with_suffix(".edges.csv")
    if path.resolve() in {out.resolve(), edge_path.resolve()} or out.resolve() == edge_path.resolve():
        raise ValueError("graph and edge outputs must be distinct from the onset input")
    if path.suffix in (".parquet", ".pq"):
        table = pd.read_parquet(path)
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        duplicates = [name for name, count in Counter(header).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate onset CSV columns: {duplicates}")
        table = pd.read_csv(path)
    missing = [c for c in INPUT_COLUMNS if c not in table.columns]
    if missing:
        raise SystemExit(f"missing columns: {missing}")
    table = table[INPUT_COLUMNS].copy()
    if args.datetime:
        for c in INPUT_COLUMNS:
            try:
                table[c] = pd.to_datetime(table[c], errors="raise")
            except (ValueError, TypeError, OverflowError):
                try:
                    table[c] = pd.to_datetime(table[c], errors="raise", format="mixed")
                except (ValueError, TypeError, OverflowError):
                    raise ValueError(f"invalid datetime onset column: {c}") from None

    graph = build_sofae_graph(table, min_support=args.min_support, dim=args.dim)
    out.parent.mkdir(parents=True, exist_ok=True)
    edges = graph.edges()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=out.parent, prefix=f".{out.name}.",
                                         suffix=".edges.tmp", encoding="utf-8", newline="",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            edges.to_csv(stream, index=False)
        graph.save(out)
        temporary.replace(edge_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"patients: {len(table):,}")
    print("node counts:", dict(zip(graph.nodes, graph.relations.counts.tolist())))
    print(f"edges with >= {args.min_support} supporting patients: {len(edges)}")
    print(f"saved {out} and {out.with_suffix('.edges.csv')}")


if __name__ == "__main__":
    main()
