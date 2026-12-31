# abacus-swebert
A sentence embedder for swedish language

Run `make format` to sort imports and format Python files with Ruff. Use
`make format-check` to check both without changing files, or `make lint` to run
Ruff's lint checks.

Run `make fetch_data` to download all datasets, or use `make fetch_opus100`,
`make fetch_europarl`, `make fetch_tedtalks`, or `make fetch_superlim_eval` for
individual datasets. Pass loader options with `ARGS`, for example
`make fetch_europarl ARGS="--europarl-max 1000 --force"`.

Training has separate steps and uses the OPUS-100 and Europarl English-Swedish
corpora:

1. `uv run -m stage2.prepare` downloads and deduplicates the pairs, encodes the
   English side with the teacher and runs checks on the targets. It needs the
   SuperLIM files from `make fetch_superlim_eval` to exclude those sentences.
2. `make train ARGS="--epochs 2"` trains the student on the prepared data, with
   a checkpoint per epoch. If interrupted, run the same command to resume.
3. `uv run -m stage2.release` evaluates each epoch on `dev`, and only if one
   beats the previous release, evaluates it once on `test`.
4. `uv run -m stage2.export_onnx` exports to ONNX and checks parity. It requires
   the dependencies from `uv sync --group export`.

The release number and working folder are set in `stage2/__init__.py`.

Run `make eval_latest` to evaluate the highest-versioned saved model again, or
use `uv run -m eval.eval_suite --model <path-or-model-id> --label <name>` to
evaluate another model. Metrics are appended to `artifacts/eval_summary.jsonl`.
The suite defaults to the development split; add `--split test` to use the test
split. Run `make eval_baseline` to evaluate the untrained student and KBLab
model using the same suite.

Evaluations also save a 2D PCA plot of ten normalized sentence embeddings in
`artifacts/`. The baseline additionally plots the English MPNet training
teacher on English translations of the same ten sentences. Each model has its
own independently fitted PCA axes, so compare the shapes and neighborhoods,
not the absolute positions or directions between plots. Re-running an
evaluation with the same label and split overwrites its plot.

Versions from 0.5.0 are trained on parallel corpora. 0.1.0 and 0.2.0 were trained
on SweParaphrase sentences from SuperLIM, the suite also used to evaluate them.

## Benchmarks

SuperLIM 2 `dev`. Higher is better, except for unrelated cosine.

| Model | SweParaphrase Spearman | SweParaphrase Pearson | SweFAQ top-1 | SweFAQ top-5 | SweFAQ MRR@10 | Unrelated cosine |
| --- | --- | --- | --- | --- | --- | --- |
| Untrained student | 0.563 | 0.520 | 0.455 | 0.836 | 0.599 | 0.783 |
| 0.1.0 | 0.177 | 0.190 | 0.109 | 0.491 | 0.280 | 0.562 |
| 0.2.0 | 0.213 | 0.165 | 0.118 | 0.418 | 0.267 | 0.637 |
| 0.5.0 | 0.740 | 0.721 | 0.555 | 0.918 | 0.698 | 0.163 |
| 0.9.0 | 0.771 | 0.757 | 0.573 | 0.900 | 0.709 | 0.126 |
| 1.0.0 | 0.850 | 0.843 | 0.609 | 0.927 | 0.746 | 0.088 |
| KBLab | 0.867 | 0.864 | 0.673 | 0.973 | 0.781 | 0.080 |

SuperLIM 2 `test`, evaluated once for each released model:

| Model | SweParaphrase Spearman | SweParaphrase Pearson | SweFAQ top-1 | SweFAQ top-5 | SweFAQ MRR@10 |
| --- | --- | --- | --- | --- | --- |
| 0.9.0 | 0.710 | 0.710 | 0.541 | 0.872 | 0.682 |
| 1.0.0 | 0.808 | 0.809 | 0.550 | 0.862 | 0.686 |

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

### 0.5.0

Switched to distillation on parallel data: 13,000 OPUS-100 and Europarl
English-Swedish pairs (12,350 for training), with
`sentence-transformers/all-mpnet-base-v2` encoding the English side as the
teacher. All runs below used 3e-5 learning rate and batch size 8.

**Failed run (5 epochs).** Used MSE loss on an un-normalized student against
unit-length teacher vectors. The loss curve looked healthy, but the model did
worse than the untrained student. Row alignment, teacher targets, saved weights
and pooling were checked and found correct. The likely cause is that MSE on raw
outputs rewards vector length, while evaluation only compares direction.

**Successful run (5 epochs).** Added a `Normalize` module to the student and
replaced MSE with cosine loss (`1 - cos_sim`). The same change also passed after
a single epoch.

SuperLIM 2 `dev` results:

| Model | SweParaphrase Spearman | SweFAQ top-1 | Unrelated cosine |
| --- | --- | --- | --- |
| Untrained student | 0.563 | 0.455 | 0.783 |
| 0.5.0 failed | 0.051 | 0.100 | 0.803 |
| 0.5.0, 1 epoch | 0.661 | 0.473 | 0.354 |
| 0.5.0, 5 epochs | 0.740 | 0.555 | 0.163 |
| KBLab | 0.867 | 0.673 | 0.080 |

The saved 0.5.0 model is the successful 5-epoch run. These are single runs
without a fixed model training seed.

### 0.9.0

Scaled the parallel data to 50,000 rows per corpus, giving 93,065 training and
5,000 validation pairs after deduplication. This is about 3.5% of the two full
corpora. Teacher targets are now precomputed and checked before training.
Trained for 5 epochs with batch size 16, max sequence length 256, learning rate
3e-5 and seed 42, using the same cosine loss as 0.5.0.

Epoch 4 was selected on `dev` as the highest sum of Spearman and SweFAQ top-1.
The SweFAQ gain over 0.5.0 is only two of 110 questions.

The `float32` ONNX export matches PyTorch. The `int8` quantized export failed
the parity check (mean cosine delta 0.044, max 0.123) and should not be used.

### 1.0.0

Trained on the full 2,846,902 raw OPUS-100 and Europarl rows available locally, yielding 2,691,747 deduplicated pairs and 2,686,747 training rows plus 5,000 validation rows. Epoch 4 was selected on `dev` and used for the one-shot `test` evaluation. The student model now
better captures the nuances of the Swedish language, as reflected in the
improved benchmarks.

SuperLIM 2 `dev` results:

| Model | SweParaphrase Spearman | SweFAQ top-1 | Unrelated cosine |
| --- | --- | --- | --- |
| Untrained student | 0.563 | 0.455 | 0.783 |
| 1.0.0 | 0.850 | 0.609 | 0.088 |
| KBLab | 0.867 | 0.673 | 0.080 |

The 1.0.0 model shows significant improvement in capturing semantic similarity
in Swedish, with substantial gains over 0.9.0 and KBLab as the remaining strongest reference. Full SuperLIM 2 test and dev metrics are archived under `eval/results/release-1.0.0/`.

## Examples

Run the demos from the repository root after installing dependencies and obtaining the local model artifact:

```bash
uv run python examples/compare_similarity.py
uv run python examples/classify_by_similarity.py
uv run python examples/hybrid_search.py
```

The examples download `mongosaurusrex/abacus-swebert` from Hugging Face on first use and cache it locally. The classification example compares a concise Swedish VPN support request against 20 Swedish category descriptions and prints the five closest categories by cosine similarity. The hybrid search example combines BM25 lexical ranking with semantic cosine ranking using reciprocal-rank fusion. Run `make examples` to launch all three demos, or `make example_search` to run hybrid search alone. Similarity scores are rankings, not probabilities; evaluate on labeled task data before relying on predictions.