from __future__ import annotations

import argparse
import json
from pathlib import Path

from .parallel_europarl import load_europarl_en_sv
from .parallel_opus100 import load_opus100_en_sv
from .superlim_eval import load_superlim_eval_datasets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and materialize all datasets upfront."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default="all",
        choices=("all", "opus100", "europarl", "tedtalks", "superlim_eval"),
    )
    parser.add_argument(
        "--opus100-max", type=int, default=50_000, help="Row cap (None for full)"
    )
    parser.add_argument(
        "--europarl-max", type=int, default=50_000, help="Row cap (None for full)"
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download and overwrite existing files"
    )
    args = parser.parse_args()

    out_dir = Path("data")
    loaders = {
        "opus100": lambda: load_opus100_en_sv(
            out_path=out_dir / "parallel/opus100_en_sv.parquet",
            max_rows=args.opus100_max,
            force=args.force,
        ),
        "europarl": lambda: load_europarl_en_sv(
            out_path=out_dir / "parallel/europarl_en_sv.parquet",
            max_rows=args.europarl_max,
            force=args.force,
        ),
        "superlim_eval": lambda: load_superlim_eval_datasets(
            out_dir=out_dir / "eval",
            force=args.force,
        ),
    }
    report = {
        name: loader()
        for name, loader in loaders.items()
        if args.dataset in ("all", name)
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
