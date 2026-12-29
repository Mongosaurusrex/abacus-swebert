from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset, Subset


class ParallelDistillDataset(Dataset[tuple[str, np.ndarray]]):
    def __init__(self, sv_texts: list[str], teacher_embeddings: np.ndarray):
        if len(sv_texts) != len(teacher_embeddings):
            raise ValueError(
                f"Row mismatch: {len(sv_texts)} texts vs {len(teacher_embeddings)} embeddings"
            )
        self.sv_texts = sv_texts
        self.teacher_embeddings = teacher_embeddings

    def __len__(self) -> int:
        return len(self.sv_texts)

    def __getitem__(self, idx: int) -> tuple[str, np.ndarray]:
        return self.sv_texts[idx], np.array(
            self.teacher_embeddings[idx], dtype=np.float32
        )


def build_precomputed_dataloaders(
    data_dir: Path,
    tokenize_fn: Callable[[list[str]], dict[str, Any]],
    batch_size: int,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    targets = np.load(data_dir / "teacher_embs.npy", mmap_mode="r")

    def collate_fn(batch):
        texts, row_ids = zip(*batch)
        return tokenize_fn(list(texts)), torch.from_numpy(targets[list(row_ids)])

    loaders = []
    for name in ("train", "val"):
        table = pq.read_table(data_dir / f"{name}.parquet", columns=["row_id", "sv"])
        rows = list(zip(table["sv"].to_pylist(), table["row_id"].to_pylist()))
        loaders.append(
            DataLoader(
                rows,
                batch_size=batch_size,
                shuffle=name == "train",
                generator=torch.Generator().manual_seed(seed),
                collate_fn=collate_fn,
                num_workers=0,
                pin_memory=False,
            )
        )
    return loaders[0], loaders[1]


def build_distill_dataloaders(
    data_paths: list[Path],
    encode_teacher_fn: Callable[[list[str]], np.ndarray],
    tokenize_fn: Callable[[list[str]], dict[str, Any]],
    batch_size: int = 64,
    val_ratio: float = 0.05,
    seed: int = 42,
    num_workers: int = 0,
    progress_fn: Callable[[int, int], None] | None = None,
) -> tuple[DataLoader, DataLoader, int, int]:
    if not data_paths:
        raise ValueError("At least one parallel data file is required.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1.")

    en_texts: list[str] = []
    sv_texts: list[str] = []
    for data_path in data_paths:
        table = pq.read_table(data_path, columns=["en", "sv"])
        en_texts.extend(table["en"].to_pylist())
        sv_texts.extend(table["sv"].to_pylist())

    n_total = len(sv_texts)
    if n_total < 2:
        raise ValueError("At least two parallel sentence pairs are required.")

    teacher_batches = []
    for start in range(0, n_total, batch_size):
        batch = en_texts[start : start + batch_size]
        embeddings = np.asarray(encode_teacher_fn(batch), dtype=np.float32)
        if embeddings.ndim != 2 or len(embeddings) != len(batch):
            raise ValueError("Teacher must return one embedding per English sentence.")
        teacher_batches.append(embeddings)
        if progress_fn is not None:
            progress_fn(
                start // batch_size + 1, (n_total + batch_size - 1) // batch_size
            )

    dataset = ParallelDistillDataset(sv_texts, np.concatenate(teacher_batches))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_val = min(n_total - 1, max(1, int(n_total * val_ratio)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_ds = Subset(dataset, train_idx.tolist())
    val_ds = Subset(dataset, val_idx.tolist())

    def collate_fn(
        batch: list[tuple[str, np.ndarray]],
    ) -> tuple[dict[str, Any], torch.Tensor]:
        texts = [item[0] for item in batch]
        targets = torch.from_numpy(np.stack([item[1] for item in batch], axis=0))
        features = tokenize_fn(texts)
        return features, targets

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    return train_loader, val_loader, len(train_ds), len(val_ds)
