import argparse
import tomllib
from collections.abc import Callable
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sentence_transformers import SentenceTransformer, models
from torch.utils.data import DataLoader

from data_loaders.distill_loader import build_distill_dataloaders
from eval.eval_suite import evaluate_suite

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATHS = [
    PROJECT_DIR / "data/parallel/opus100_en_sv.parquet",
    PROJECT_DIR / "data/parallel/europarl_en_sv.parquet",
]


def log_progress(label: str, step: int, total: int, loss: float | None = None) -> None:
    if step == 1 or step % 50 == 0 or step == total:
        loss_text = f" | Loss: {loss:.6f}" if loss is not None else ""
        print(f"{label} | Batch {step}/{total}{loss_text}", flush=True)


def run_epoch(
    student: SentenceTransformer,
    loader: DataLoader,
    device: torch.device,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    optimizer: torch.optim.Optimizer | None = None,
    progress_fn: Callable[[int, int, float], None] | None = None,
) -> tuple[float, list[float]]:
    training = optimizer is not None
    student.train(training)
    total_loss = 0.0
    total_examples = 0
    losses = []
    with torch.set_grad_enabled(training):
        for step, (features, targets) in enumerate(loader, start=1):
            features = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in features.items()
            }
            targets = targets.to(device)
            if optimizer is not None:
                optimizer.zero_grad()
            output = student.forward(features)
            loss = criterion(output["sentence_embedding"], targets)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            loss_value = loss.item()
            losses.append(loss_value)
            total_loss += loss_value * len(targets)
            total_examples += len(targets)
            if progress_fn is not None:
                progress_fn(step, len(loader), loss_value)
    return total_loss / total_examples, losses


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Swedish sentence encoder.")
    parser.add_argument("--data", type=Path, nargs="+", default=DEFAULT_DATA_PATHS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    missing = [path for path in args.data if not path.is_file()]
    if missing:
        parser.error(f"Parallel data not found: {missing}. Run make fetch_data first.")

    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    word_emb = models.Transformer("KB/bert-base-swedish-cased", max_seq_length=384)
    pooling = models.Pooling(
        word_emb.get_word_embedding_dimension(), pooling_mode="mean"
    )
    student = SentenceTransformer(
        modules=[word_emb, pooling, models.Normalize()], device=device
    )
    teacher = SentenceTransformer(
        "sentence-transformers/all-mpnet-base-v2", device=device
    )
    teacher.eval()

    print("Encoding English teacher sentences...")
    train_loader, val_loader, train_size, val_size = build_distill_dataloaders(
        data_paths=args.data,
        encode_teacher_fn=partial(
            teacher.encode, convert_to_numpy=True, show_progress_bar=False
        ),
        tokenize_fn=student.preprocess,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        progress_fn=partial(log_progress, "Teacher encoding"),
    )
    del teacher
    print(f"Training on {train_size} pairs; validating on {val_size} pairs.")

    def criterion(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1 - torch.nn.functional.cosine_similarity(output, target).mean()

    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-5)
    losses = []
    for epoch in range(args.epochs):
        train_loss, batch_losses = run_epoch(
            student,
            train_loader,
            device,
            criterion,
            optimizer,
            progress_fn=partial(
                log_progress, f"Epoch {epoch + 1}/{args.epochs} | Train"
            ),
        )
        val_loss, _ = run_epoch(
            student,
            val_loader,
            device,
            criterion,
            progress_fn=partial(
                log_progress, f"Epoch {epoch + 1}/{args.epochs} | Validation"
            ),
        )
        losses.extend(batch_losses)
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Train loss: {train_loss:.6f} | Validation loss: {val_loss:.6f}"
        )

    student.eval()
    with (PROJECT_DIR / "pyproject.toml").open("rb") as project_file:
        version = tomllib.load(project_file)["project"]["version"]

    artifact_dir = PROJECT_DIR / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    model_path = artifact_dir / f"abacus-swebert-{version}"
    student.save(str(model_path))

    plot_path = artifact_dir / f"training-loss-{version}.png"
    figure, axes = plt.subplots()
    axes.plot(range(1, len(losses) + 1), losses)
    for epoch_idx in range(1, args.epochs):
        axes.axvline(
            epoch_idx * len(train_loader), color="gray", linestyle="--", linewidth=0.8
        )
    axes.set_xlabel("Training step")
    axes.set_ylabel("Cosine loss")
    axes.set_title(f"Training loss ({args.epochs} epochs)")
    figure.tight_layout()
    figure.savefig(plot_path)
    plt.close(figure)
    print(f"Saved model to {model_path}")
    print(f"Saved loss plot to {plot_path}")

    evaluate_suite(student, model_name=str(model_path), label=version)


if __name__ == "__main__":
    main()
