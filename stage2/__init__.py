from pathlib import Path

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / "data/stage2/full"
MODEL_DIR = ROOT / "artifacts" / f"abacus-swebert-{VERSION}"
RESULTS_DIR = ROOT / "eval/results" / f"release-{VERSION}"
TEACHER = "sentence-transformers/all-mpnet-base-v2"
STUDENT = "KB/bert-base-swedish-cased"
