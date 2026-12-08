from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_dataset

from ._common import extract_en_sv, write_en_sv_parquet

DATASET_ID = "sentence-transformers/parallel-sentences-europarl"
CONFIG_NAME = "en-sv"


def load_europarl_en_sv(
    out_path: Path = Path("data/parallel/europarl_en_sv.parquet"),
    max_rows: int | None = None,
    seed: int = 42,
    force: bool = False,
) -> dict[str, str | int]:
    if out_path.exists() and not force:
        return {
            "path": str(out_path),
            "rows": int(pq.read_metadata(out_path).num_rows),
            "cached": 1,
        }

    ds = load_dataset(
        DATASET_ID, CONFIG_NAME, split="train", streaming=max_rows is not None
    )
    if max_rows is not None:
        ds = ds.shuffle(seed=seed, buffer_size=50_000)

    pairs: list[tuple[str, str]] = []
    for row in ds:
        pair = extract_en_sv(row)
        if pair is not None:
            pairs.append(pair)
        if max_rows is not None and len(pairs) >= max_rows:
            break

    return write_en_sv_parquet(pairs, out_path)
