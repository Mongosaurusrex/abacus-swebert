from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, load_dataset

REPO_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("sprakbanken-se/superlim-2", "superlim-2"),
    ("sbx/superlim-2", "superlim-2"),
)


def _load_config_split(config_name: str, split: str) -> Dataset:
    last_err: Exception | None = None
    for repo_id, _ in REPO_CANDIDATES:
        try:
            ds = load_dataset(repo_id, config_name, split=split)
            if isinstance(ds, Dataset):
                return ds
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed loading {config_name} split='{split}'") from last_err


def load_superlim_eval_datasets(
    out_dir: Path = Path("data/eval"),
    splits: tuple[str, ...] = ("dev", "test"),
    force: bool = False,
) -> dict[str, dict[str, str | int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, str | int]] = {}

    for task in ("sweparaphrase", "swefaq"):
        for split in splits:
            out_path = out_dir / f"{task}_{split}.parquet"
            key = f"{task}_{split}"
            if out_path.exists() and not force:
                summary[key] = {
                    "path": str(out_path),
                    "rows": int(pq.read_metadata(out_path).num_rows),
                    "cached": 1,
                }
                continue

            ds = _load_config_split(task, split)
            table = pa.Table.from_pandas(ds.to_pandas(), preserve_index=False)
            pq.write_table(table, out_path)
            summary[key] = {"path": str(out_path), "rows": len(ds), "cached": 0}

    return summary
