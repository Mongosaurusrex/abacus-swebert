import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from data_loaders.distill_loader import build_distill_dataloaders
from train import log_progress, run_epoch


def encode_teacher(texts):
    return np.array([[int(text[-1])] for text in texts], dtype=np.float32)


def tokenize(texts):
    return {"input": torch.tensor([[float(text[-1])] for text in texts])}


class ExampleStudent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1, bias=False)

    def forward(self, features):
        assert features["metadata"] == ["text"]
        return {"sentence_embedding": self.linear(features["input"])}


class DistillationTrainingTests(unittest.TestCase):
    def test_parallel_files_remain_aligned_and_split_reproducibly(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / "one.parquet", Path(directory) / "two.parquet"]
            for path, numbers in zip(paths, ([1, 2], [3, 4])):
                pq.write_table(
                    pa.table(
                        {
                            "en": [f"en{number}" for number in numbers],
                            "sv": [f"sv{number}" for number in numbers],
                        }
                    ),
                    path,
                )
            progress = []
            train, val, train_size, val_size = build_distill_dataloaders(
                paths,
                encode_teacher,
                tokenize,
                batch_size=3,
                val_ratio=0.25,
                progress_fn=lambda step, total: progress.append((step, total)),
            )
            train_again, val_again, _, _ = build_distill_dataloaders(
                paths, encode_teacher, tokenize, batch_size=2, val_ratio=0.25
            )
            self.assertEqual((train_size, val_size), (3, 1))
            self.assertEqual(progress, [(1, 2), (2, 2)])
            self.assertEqual(train.dataset.indices, train_again.dataset.indices)
            self.assertEqual(val.dataset.indices, val_again.dataset.indices)
            seen = []
            for loader in (train, val):
                for features, targets in loader:
                    self.assertTrue(torch.equal(features["input"], targets))
                    seen.extend(targets.flatten().tolist())
            self.assertEqual(sorted(seen), [1, 2, 3, 4])

    def test_invalid_loader_arguments(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            build_distill_dataloaders([], encode_teacher, tokenize)
        with self.assertRaisesRegex(ValueError, "val_ratio"):
            build_distill_dataloaders(
                [Path("unused")], encode_teacher, tokenize, val_ratio=1
            )

    def test_training_updates_weights_but_validation_does_not(self):
        student = ExampleStudent()
        loader = DataLoader(
            [
                (
                    {"input": torch.tensor([1.0]), "metadata": "text"},
                    torch.tensor([2.0]),
                ),
                (
                    {"input": torch.tensor([2.0]), "metadata": "text"},
                    torch.tensor([4.0]),
                ),
            ],
            batch_size=1,
        )
        optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
        before = student.linear.weight.detach().clone()
        progress = []
        _, losses = run_epoch(
            student,
            loader,
            torch.device("cpu"),
            torch.nn.MSELoss(),
            optimizer,
            progress_fn=lambda step, total, loss: progress.append((step, total, loss)),
        )
        after = student.linear.weight.detach().clone()
        self.assertFalse(torch.equal(before, after))
        self.assertEqual(len(losses), 2)
        self.assertEqual(
            [(step, total) for step, total, _ in progress], [(1, 2), (2, 2)]
        )
        self.assertEqual([loss for _, _, loss in progress], losses)
        run_epoch(student, loader, torch.device("cpu"), torch.nn.MSELoss())
        self.assertTrue(torch.equal(after, student.linear.weight.detach()))
        self.assertFalse(student.training)

    def test_log_progress_reports_first_interval_and_last(self):
        output = io.StringIO()
        with redirect_stdout(output):
            for step in (1, 2, 50, 51, 75):
                log_progress("Train", step, 75, 0.125)
        self.assertEqual(
            output.getvalue().splitlines(),
            [
                "Train | Batch 1/75 | Loss: 0.125000",
                "Train | Batch 50/75 | Loss: 0.125000",
                "Train | Batch 75/75 | Loss: 0.125000",
            ],
        )


if __name__ == "__main__":
    unittest.main()
