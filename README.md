# abacus-swebert
A sentence embedder for swedish language

Run `make format` to sort imports and format Python files with Ruff. Use
`make format-check` to check both without changing files, or `make lint` to run
Ruff's lint checks.

Run `make fetch_data` to download all datasets, or use `make fetch_opus100`,
`make fetch_europarl`, `make fetch_tedtalks`, or `make fetch_superlim_eval` for
individual datasets. Pass loader options with `ARGS`, for example
`make fetch_europarl ARGS="--europarl-max 1000 --force"`.

After training, the model and batch loss plot are saved in `artifacts/` with the
version from `pyproject.toml` in their names. Re-running the same version
overwrites the corresponding artifacts.

Training also runs the evaluation suite and appends its metrics to
`eval/results/eval_summary.jsonl`. Run `make eval_latest` to evaluate the
highest-versioned saved model again, or use `uv run -m eval.eval_suite --model
<path-or-model-id> --label <name>` to evaluate another model. The suite defaults
to the development split; add `--split test` to use the test split.
Run `make eval_baseline` to evaluate the untrained student and KBLab teacher
using the same suite.

The current training data comes from a dataset we also plan to use for
benchmarking, so these results are only intended to assess the training method,
not the model's final benchmark performance. In the future, we plan to train on
a larger dataset and keep the benchmark data separate.

## Version log

### 0.1.0

Trained the student model for a single pass through the unique sentences in the
SweParaphrase training split. The student learns to match embeddings produced by
the KBLab sentence transformer.

### 0.2.0

Introduced five training epochs, shuffling the sentences before each epoch. The
loss plot tracks batch losses across all epochs and marks the epoch boundaries.

Added an evaluation suite that records SweParaphrase, embedding geometry, and
SweFAQ metrics in a JSONL results file. The previous text reports in `artifacts/`
are deprecated and retained for historical reference; new runs no longer create
them.