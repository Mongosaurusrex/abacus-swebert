import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from datasets import Dataset

from eval.eval_suite import latest_checkpoint
from eval.tasks.faq import evaluate_swefaq
from eval.tasks.sts import evaluate_sweparaphrase


class ExampleModel:
    def encode(self, texts, **kwargs):
        vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [0.6, 0.8]}
        return np.array([vectors[text] for text in texts])


class EvaluationSuiteTests(unittest.TestCase):
    def test_latest_checkpoint_uses_version_order(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact_dir = Path(directory)
            for name in (
                "abacus-swebert-0.9.0",
                "abacus-swebert-0.10.0",
                "abacus-swebert-invalid",
            ):
                (artifact_dir / name).mkdir()
            self.assertEqual(latest_checkpoint(artifact_dir)[1], "0.10.0")

    def test_sweparaphrase_sentence_columns(self):
        dataset = Dataset.from_dict(
            {
                "sentence_1": ["a", "a", "a"],
                "sentence_2": ["a", "b", "c"],
                "label": [5, 0, 3],
            }
        )
        with patch("eval.tasks.sts._load_sweparaphrase_split", return_value=dataset):
            metrics = evaluate_sweparaphrase(ExampleModel())
        self.assertEqual(metrics["sweparaphrase_dev_n_pairs"], 3)
        self.assertEqual(metrics["sweparaphrase_dev_spearman"], 1.0)

    def test_swefaq_candidate_ranking(self):
        dataset = Dataset.from_dict(
            {
                "question": ["a", "b"],
                "candidate_answers": [["a", "b"], ["a", "b"]],
                "label": [0, 0],
            }
        )
        with patch("eval.tasks.faq._load_swefaq_split", return_value=dataset):
            metrics = evaluate_swefaq(ExampleModel())
        self.assertEqual(metrics["swefaq_dev_top1_acc"], 0.5)
        self.assertEqual(metrics["swefaq_dev_top5_acc"], 1.0)
        self.assertEqual(metrics["swefaq_dev_mrr_at_10"], 0.75)


if __name__ == "__main__":
    unittest.main()
