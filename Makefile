setup:
	uv sync

smoke_test:
	uv run smoke_test.py

eval_baseline:
	uv run eval/eval_baseline.py

eval_latest:
	uv run -m eval.eval_suite --latest

train:
	uv run train.py

hf_login:
	hf auth login