import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
from datasets import Dataset

from eval.eval_suite import evaluate_suite, latest_checkpoint
from eval.tasks.faq import _load_swefaq_split, evaluate_swefaq
from eval.tasks.geometry import (
    CONTRASTIVE_PAIRS,
    SAMPLE_SWEDISH_SENTENCES,
    plot_embedding_geometry,
)
from eval.tasks.sts import _load_sweparaphrase_split, evaluate_sweparaphrase


class ExampleModel:
    def encode(self, texts, **kwargs):
        vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [0.6, 0.8]}
        return np.array([vectors[text] for text in texts])


class EvaluationSuiteTests(unittest.TestCase):
    def test_dataset_fallback_reports_loaded_repository(self):
        dataset = Dataset.from_dict({"text": ["a"]})
        for module, loader, config in (
            ("eval.tasks.sts", _load_sweparaphrase_split, "sweparaphrase"),
            ("eval.tasks.faq", _load_swefaq_split, "swefaq"),
        ):
            with self.subTest(config=config):
                with patch(
                    f"{module}.load_dataset", side_effect=[RuntimeError(), dataset]
                ):
                    loaded, repo_id, config_name = loader("test")
                self.assertIs(loaded, dataset)
                self.assertEqual(repo_id, "sbx/superlim-2")
                self.assertEqual(config_name, config)

    def test_summary_records_evaluation_inputs(self):
        paraphrase = Dataset.from_dict(
            {
                "sentence_1": ["a", "a", "a"],
                "sentence_2": ["a", "b", "c"],
                "label": [5, 0, 3],
            }
        )
        faq = Dataset.from_dict({"question": ["a", "b"], "answer": ["a", "b"]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "results.jsonl"
            out.write_text('{"label": "previous"}\n', encoding="utf-8")
            with (
                patch(
                    "eval.tasks.sts._load_sweparaphrase_split",
                    return_value=(paraphrase, "primary/sts", "sweparaphrase"),
                ),
                patch(
                    "eval.tasks.faq._load_swefaq_split",
                    return_value=(faq, "fallback/faq", "swefaq"),
                ),
                patch(
                    "eval.eval_suite.evaluate_geometry",
                    return_value={"geom_unrelated_cos_mean": 0.5},
                ),
                patch("eval.eval_suite.plot_embedding_geometry"),
            ):
                evaluate_suite(
                    ExampleModel(),
                    model_name="Example",
                    label="example",
                    split="test",
                    batch_size=7,
                    out=out,
                    artifact_dir=root,
                )
            previous, result = [
                json.loads(line)
                for line in out.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(previous, {"label": "previous"})
            inputs = result["inputs"]
            self.assertEqual(inputs["encoding"]["batch_size"], 7)
            self.assertTrue(inputs["encoding"]["normalize_embeddings"])
            self.assertEqual(inputs["sweparaphrase"]["dataset"], "primary/sts")
            self.assertEqual(inputs["sweparaphrase"]["split"], "test")
            self.assertEqual(inputs["swefaq"]["dataset"], "fallback/faq")
            self.assertEqual(inputs["swefaq"]["format"], "shared_answer_pool")
            self.assertEqual(inputs["swefaq"]["max_candidates"], 500)
            self.assertEqual(inputs["swefaq"]["seed"], 42)
            self.assertFalse(inputs["swefaq"]["sampling_applied"])
            self.assertEqual(
                inputs["geometry"]["sample_sentences"], SAMPLE_SWEDISH_SENTENCES
            )
            self.assertEqual(
                inputs["geometry"]["contrastive_pairs"],
                [list(pair) for pair in CONTRASTIVE_PAIRS],
            )
            self.assertEqual(inputs["geometry"]["plot_dimensions"], 2)
            self.assertEqual(result["sweparaphrase_test_n_pairs"], 3)
            self.assertEqual(result["swefaq_test_top1_acc"], 1.0)

    def test_embedding_plot_and_input_validation(self):
        class PlotModel:
            def encode(self, texts, **kwargs):
                return np.eye(len(texts), 4)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plots" / "geometry.png"
            with patch("eval.tasks.geometry.plt.close"):
                plot_embedding_geometry(
                    PlotModel(), ["a", "b", "c", "d"], "Example", path
                )
                figure = plt.gcf()
            self.assertEqual(figure.axes[0].name, "rectilinear")
            self.assertEqual(figure.axes[0].collections[0].get_offsets().shape, (4, 2))
            plt.close(figure)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            plot_embedding_geometry(PlotModel(), ["a", "b"], "Example", path)
            with self.assertRaisesRegex(ValueError, "2D PCA"):
                plot_embedding_geometry(PlotModel(), ["a"], "Example", path)

    def test_evaluation_writes_plot_and_metrics(self):
        class PlotModel:
            def encode(self, texts, **kwargs):
                return np.eye(len(texts))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch("eval.eval_suite.evaluate_sweparaphrase", return_value={}),
                patch("eval.eval_suite.evaluate_geometry", return_value={}),
                patch("eval.eval_suite.evaluate_swefaq", return_value={}),
            ):
                evaluate_suite(
                    PlotModel(),
                    model_name="Example",
                    label="../example",
                    out=root / "results.jsonl",
                    artifact_dir=root / "plots",
                )
            self.assertTrue((root / "results.jsonl").is_file())
            self.assertTrue(
                (root / "plots" / "embedding-geometry-example-dev.png").is_file()
            )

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
        metadata = {}
        with patch(
            "eval.tasks.sts._load_sweparaphrase_split",
            return_value=(dataset, "example/dataset", "sweparaphrase"),
        ):
            metrics = evaluate_sweparaphrase(ExampleModel(), input_metadata=metadata)
        self.assertEqual(metrics["sweparaphrase_dev_n_pairs"], 3)
        self.assertEqual(metrics["sweparaphrase_dev_spearman"], 1.0)
        self.assertEqual(metadata["dataset"], "example/dataset")
        self.assertEqual(metadata["split"], "dev")
        self.assertEqual(metadata["columns"]["sentence_a"], "sentence_1")

    def test_swefaq_candidate_ranking(self):
        dataset = Dataset.from_dict(
            {
                "question": ["a", "b"],
                "candidate_answers": [["a", "b"], ["a", "b"]],
                "label": [0, 0],
            }
        )
        metadata = {}
        with patch(
            "eval.tasks.faq._load_swefaq_split",
            return_value=(dataset, "example/dataset", "swefaq"),
        ):
            metrics = evaluate_swefaq(ExampleModel(), input_metadata=metadata)
        self.assertEqual(metrics["swefaq_dev_top1_acc"], 0.5)
        self.assertEqual(metrics["swefaq_dev_top5_acc"], 1.0)
        self.assertEqual(metrics["swefaq_dev_mrr_at_10"], 0.75)
        self.assertEqual(metadata["dataset"], "example/dataset")
        self.assertEqual(metadata["format"], "per_question_candidates")


if __name__ == "__main__":
    unittest.main()
