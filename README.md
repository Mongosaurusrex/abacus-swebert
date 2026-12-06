# abacus-swebert
A sentence embedder for swedish language

After training, the model, batch loss plot, and evaluation report are saved in
`artifacts/` with the version from `pyproject.toml` in their names. Standalone
baseline evaluation writes a separate `evaluation-baseline-<version>.txt` report.
Re-running the same version overwrites the corresponding artifacts.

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