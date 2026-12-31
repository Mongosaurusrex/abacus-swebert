.PHONY: setup format format-check lint smoke_test eval_baseline eval_latest train hf_login upload_model examples example_similarity example_classification example_search fetch_data fetch_opus100 fetch_europarl fetch_tedtalks fetch_superlim_eval

HF_REPO ?= mongosaurusrex/abacus-swebert
MODEL_DIR ?= artifacts/abacus-swebert-1.0.0

setup:
	uv sync

format:
	uv run ruff check --select I --fix .
	uv run ruff format .

format-check:
	uv run ruff check --select I .
	uv run ruff format --check .

lint:
	uv run ruff check .

fetch_data:
	uv run -m data_loaders.fetch_all $(ARGS)

fetch_opus100:
	uv run -m data_loaders.fetch_all opus100 $(ARGS)

fetch_europarl:
	uv run -m data_loaders.fetch_all europarl $(ARGS)

fetch_superlim_eval:
	uv run -m data_loaders.fetch_all superlim_eval $(ARGS)

smoke_test:
	uv run smoke_test.py

eval_baseline:
	uv run -m eval.eval_baseline

eval_latest:
	uv run -m eval.eval_suite --latest

train:
	uv run train.py $(ARGS)

examples: example_similarity example_classification example_search

example_similarity:
	uv run python examples/compare_similarity.py $(ARGS)

example_classification:
	uv run python examples/classify_by_similarity.py $(ARGS)

example_search:
	uv run python examples/hybrid_search.py $(ARGS)

hf_login:
	hf auth login

upload_model:
	test -d "$(MODEL_DIR)" || (echo "Model directory not found: $(MODEL_DIR)" && exit 1)
	hf upload "$(HF_REPO)" "$(MODEL_DIR)" . --repo-type model --commit-message "Upload abacus-swebert 1.0.0"