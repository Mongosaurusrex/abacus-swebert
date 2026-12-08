import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from packaging.version import InvalidVersion, Version
from sentence_transformers import SentenceTransformer

from eval.tasks import evaluate_geometry, evaluate_swefaq, evaluate_sweparaphrase


def evaluate_suite(
    model,
    *,
    model_name: str,
    label: str,
    split: str = "dev",
    batch_size: int = 64,
    out: Path = Path("eval/results/eval_summary.jsonl"),
) -> None:
    metrics: dict[str, float | int | str] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "model": model_name,
        "split": split,
    }

    metrics.update(evaluate_sweparaphrase(model, split=split, batch_size=batch_size))
    metrics.update(evaluate_geometry(model, batch_size=batch_size))
    metrics.update(evaluate_swefaq(model, split=split, batch_size=batch_size))

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(metrics) + "\n")

    print(f"Evaluation results saved to {out}")


def latest_checkpoint(artifact_dir: Path) -> tuple[Path, str]:
    checkpoints = []
    for path in artifact_dir.glob("abacus-swebert-*"):
        if not path.is_dir():
            continue
        version = path.name.removeprefix("abacus-swebert-")
        try:
            checkpoints.append((Version(version), path, version))
        except InvalidVersion:
            continue
    if not checkpoints:
        raise FileNotFoundError(
            f"No versioned abacus-swebert checkpoints found in {artifact_dir}"
        )
    _, path, version = max(checkpoints, key=lambda checkpoint: checkpoint[0])
    return path, version


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Swedish embedding model")
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", help="Local checkpoint path or HF model ID")
    model_group.add_argument(
        "--latest",
        action="store_true",
        help="Use the highest-versioned local checkpoint",
    )
    parser.add_argument(
        "--label", help="Short name for reports (defaults to the version with --latest)"
    )
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--out", type=Path, default=Path("eval/results/eval_summary.jsonl")
    )
    args = parser.parse_args()

    if args.latest:
        try:
            model_path, version = latest_checkpoint(
                Path(__file__).resolve().parent.parent / "artifacts"
            )
        except FileNotFoundError as error:
            parser.error(str(error))
        model_name = str(model_path)
        label = args.label or version
    else:
        if not args.label:
            parser.error("--label is required with --model")
        model_name = args.model
        label = args.label

    model = SentenceTransformer(model_name)
    evaluate_suite(
        model,
        model_name=model_name,
        label=label,
        split=args.split,
        batch_size=args.batch_size,
        out=args.out,
    )


if __name__ == "__main__":
    main()
