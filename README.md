# abacus-swebert
A sentence embedder for swedish language

Run `make format` to sort imports and format Python files with Ruff. Use
`make format-check` to check both without changing files, or `make lint` to run
Ruff's lint checks.

Run `make fetch_data` to download all datasets, or use `make fetch_opus100`,
`make fetch_europarl`, `make fetch_tedtalks`, or `make fetch_superlim_eval` for
individual datasets. Pass loader options with `ARGS`, for example
`make fetch_europarl ARGS="--europarl-max 1000 --force"`.

Run `make train` after fetching the data. Training uses both OPUS-100 and
Europarl English-Swedish pairs by default: the English teacher embeddings are
computed once per run, and the student learns to match them from the paired
Swedish sentences. A seeded 5% of the pairs is held out for validation. For
example, `make train ARGS="--data data/parallel/opus100_en_sv.parquet --epochs 1"`
trains on one corpus for one epoch. Use `--batch-size`, `--val-ratio`, and
`--seed` to adjust batching and the validation split.

After training, the model and batch loss plot are saved in `artifacts/` with the
version from `pyproject.toml` in their names. Re-running the same version
overwrites the corresponding artifacts.

Training also runs the evaluation suite and appends its metrics to
`eval/results/eval_summary.jsonl`. New records include the actual dataset
repositories, configurations, splits, input columns, encoding settings, FAQ
candidate settings when applicable, and the fixed geometry sentences. Older
records are not modified. Run `make eval_latest` to evaluate the
highest-versioned saved model again, or use `uv run -m eval.eval_suite --model
<path-or-model-id> --label <name>` to evaluate another model. The suite defaults
to the development split; add `--split test` to use the test split.
Run `make eval_baseline` to evaluate the untrained student and KBLab teacher
using the same suite.

Evaluations also save a 2D PCA plot of ten normalized sentence embeddings in
`artifacts/`. The baseline additionally plots the English MPNet training
teacher on English translations of the same ten sentences. Each model has its
own independently fitted PCA axes, so compare the shapes and neighborhoods,
not the absolute positions or directions between plots. Re-running an
evaluation with the same label and split overwrites its plot.

The current training pipeline uses parallel corpora rather than the SuperLim
data used by the evaluation suite. Previously saved versions were trained on
SuperLim, so their evaluation results are not directly comparable.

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