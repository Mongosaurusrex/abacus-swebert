import argparse
import json
import math
import subprocess
import time
from collections.abc import Callable

import torch
from sentence_transformers import SentenceTransformer, models
from torch.utils.data import DataLoader, Subset

from data_loaders.distill_loader import build_precomputed_dataloaders
from stage2 import ROOT, STUDENT, WORK_DIR

# One epoch is added after this one if val loss still fell by more than MIN_GAIN.
EXTEND_AFTER, MIN_GAIN = 3, 0.02


def log_progress(label: str, step: int, total: int, loss: float | None = None) -> None:
    if step == 1 or step % 50 == 0 or step == total:
        loss_text = f" | Loss: {loss:.6f}" if loss is not None else ""
        print(f"{label} | Batch {step}/{total}{loss_text}", flush=True)


def cosine_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1 - torch.nn.functional.cosine_similarity(output, target).mean()


def memory_report() -> str:
    swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    mps = torch.mps.driver_allocated_memory() / 1e9
    return f"MPS {mps:.2f} GB | swap {' '.join(swap.split()[:6])}"


def monitor(label: str, step: int, total: int, loss: float) -> None:
    if not math.isfinite(loss):
        raise RuntimeError(f"Non-finite loss at {label} batch {step}")
    log_progress(label, step, total, loss)
    if step == 1 or step % 500 == 0 or step == total:
        print(f"MEMORY {label} batch {step} | {memory_report()}", flush=True)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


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
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=2000)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not (WORK_DIR / "manifest.json").is_file():
        parser.error("Preflight has not passed. Run python -m stage2.prepare first.")

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    word_emb = models.Transformer(STUDENT, max_seq_length=args.max_seq_length)
    pooling = models.Pooling(768, pooling_mode="mean")
    student = SentenceTransformer(
        modules=[word_emb, pooling, models.Normalize()], device=device
    )
    train_loader, val_loader = build_precomputed_dataloaders(
        WORK_DIR, student.preprocess, args.batch_size, args.seed
    )
    print(
        f"Device {device} | train {len(train_loader.dataset)} | "
        f"val {len(val_loader.dataset)} | {vars(args)}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)
    resume_path = WORK_DIR / "resume.pt"
    history_path = WORK_DIR / "history.json"
    history = []
    state = {"epoch": 1, "step": 0, "loss_sum": 0.0, "seconds": 0.0}
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        # Keeps an extended run extended when the original command is rerun.
        args.epochs = max(args.epochs, saved["config"]["epochs"])
        if saved["config"] != vars(args):
            parser.error(f"Resume with the original settings: {saved['config']}")
        student.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        if history_path.exists():
            history = json.loads(history_path.read_text())["epochs"]
        print(f"RESUMING at epoch {state['epoch']} batch {state['step']}", flush=True)

    def save_resume() -> None:
        temporary = resume_path.with_suffix(".tmp")
        torch.save(
            {
                "model": student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "state": state,
                "config": vars(args),
            },
            temporary,
        )
        temporary.replace(resume_path)

    total_batches = len(train_loader)
    epoch = state["epoch"]
    while epoch <= args.epochs:
        done = state["step"]
        # Seeded per epoch so a resumed run continues with the same batch order.
        order = torch.randperm(
            len(train_loader.dataset),
            generator=torch.Generator().manual_seed(args.seed + epoch),
        ).tolist()
        remaining = DataLoader(
            Subset(train_loader.dataset, order[done * args.batch_size :]),
            batch_size=args.batch_size,
            collate_fn=train_loader.collate_fn,
        )
        started = time.monotonic() - state["seconds"]

        def on_step(
            step: int,
            total: int,
            loss: float,
            done: int = done,
            epoch: int = epoch,
            order: list[int] = order,
            started: float = started,
        ) -> None:
            position = done + step
            monitor(f"Epoch {epoch} | Train", position, total_batches, loss)
            size = min(
                args.batch_size,
                len(order) - (position - 1) * args.batch_size,
            )
            state.update(
                step=position,
                loss_sum=state["loss_sum"] + loss * size,
                seconds=time.monotonic() - started,
            )
            if position % args.save_every == 0 or position == total_batches:
                save_resume()

        if done < total_batches:
            run_epoch(
                student, remaining, device, cosine_loss, optimizer, progress_fn=on_step
            )
        train_loss = state["loss_sum"] / len(order)
        val_loss, _ = run_epoch(student, val_loader, device, cosine_loss)
        record = {
            "epoch": epoch,
            "train_cos_loss": train_loss,
            "val_cos_loss": val_loss,
            "seconds": round(time.monotonic() - started),
            "memory": memory_report(),
        }
        if epoch == args.epochs == EXTEND_AFTER:
            gain = 1 - val_loss / history[-1]["val_cos_loss"]
            args.epochs += gain > MIN_GAIN
            print(f"EXTEND CHECK gain {gain:.2%} -> {args.epochs} epochs", flush=True)
        metadata = {
            **record,
            "config": vars(args),
            "git_commit": git("rev-parse", "HEAD"),
            "git_uncommitted": git("status", "--short").splitlines(),
        }
        checkpoint = WORK_DIR / "checkpoints" / f"epoch-{epoch}"
        student.save(str(checkpoint))
        (checkpoint / "training_metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )
        history.append(record)
        (WORK_DIR / "history.json").write_text(
            json.dumps({"config": vars(args), "epochs": history}, indent=2)
        )
        print(f"SAVED {json.dumps(record)}", flush=True)
        state.update(epoch=epoch + 1, step=0, loss_sum=0.0, seconds=0.0)
        save_resume()
        epoch += 1


if __name__ == "__main__":
    main()
