setup:
	uv sync

smoke_test:
	uv run smoke_test.py

eval_baseline:
	uv run eval_baseline.py

train:
	uv run train.py

hf_login:
	hf auth login