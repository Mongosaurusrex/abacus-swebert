from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

_WS_RE = re.compile(r"\s+")


def clean_str(val: Any) -> str:
    if not isinstance(val, str):
        return ""
    return _WS_RE.sub(" ", val).strip()


def extract_en_sv(row: dict[str, Any]) -> tuple[str, str] | None:
    if "english" in row and "non_english" in row:
        en, sv = clean_str(row["english"]), clean_str(row["non_english"])
    elif "translation" in row and isinstance(row["translation"], dict):
        en = clean_str(row["translation"].get("en"))
        sv = clean_str(row["translation"].get("sv"))
    else:
        raise KeyError(f"Unsupported row schema keys: {list(row.keys())}")

    if not en or not sv:
        return None
    return en, sv


def write_en_sv_parquet(
    pairs: list[tuple[str, str]], out_path: Path
) -> dict[str, str | int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "en": [en for en, _ in pairs],
            "sv": [sv for _, sv in pairs],
        }
    )
    pq.write_table(table, out_path)
    return {"path": str(out_path), "rows": len(pairs), "cached": 0}
