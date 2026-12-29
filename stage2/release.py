import json
import shutil

from sentence_transformers import SentenceTransformer

from eval.eval_suite import evaluate_suite
from stage2 import MODEL_DIR, RESULTS_DIR, VERSION, WORK_DIR
from train import git

SPEARMAN = "sweparaphrase_dev_spearman"
TOP1 = "swefaq_dev_top1_acc"
UNRELATED = "geom_unrelated_cos_mean"
# 0.9.0 dev scores to beat; unrelated cosine may not exceed 0.5.0's.
MIN_SPEARMAN, MIN_TOP1, MAX_UNRELATED = 0.77139, 0.57273, 0.163


def evaluate(path, label: str, split: str) -> dict:
    out = RESULTS_DIR / f"{split}.jsonl"
    evaluate_suite(
        SentenceTransformer(str(path)),
        model_name=str(path),
        label=label,
        split=split,
        out=out,
        artifact_dir=RESULTS_DIR,
    )
    return json.loads(out.read_text().splitlines()[-1])


def main() -> None:
    if (RESULTS_DIR / "test.jsonl").exists():
        raise SystemExit("The test split was already evaluated for this release.")
    history = json.loads((WORK_DIR / "history.json").read_text())
    if len(history["epochs"]) != history["config"]["epochs"]:
        raise SystemExit("Training is incomplete.")

    dev = {}
    for record in history["epochs"]:
        epoch = record["epoch"]
        path = WORK_DIR / "checkpoints" / f"epoch-{epoch}"
        m = dev[epoch] = evaluate(path, f"{VERSION}-epoch-{epoch}", "dev")
        print(f"DEV epoch {epoch}: {m[SPEARMAN]} {m[TOP1]} {m[UNRELATED]}")

    passing = [
        epoch
        for epoch, m in dev.items()
        if m[SPEARMAN] > MIN_SPEARMAN
        and m[TOP1] > MIN_TOP1
        and m[UNRELATED] < MAX_UNRELATED
    ]
    if not passing:
        raise SystemExit("DEV GATE FAILED: no checkpoint beats 0.9.0.")
    best = max(passing, key=lambda e: dev[e][SPEARMAN] + dev[e][TOP1])
    shutil.copytree(WORK_DIR / "checkpoints" / f"epoch-{best}", MODEL_DIR)
    print(f"SELECTED epoch {best}", flush=True)

    test = evaluate(MODEL_DIR, VERSION, "test")
    metadata = {
        "version": VERSION,
        "selected_epoch": best,
        "dev_gate": {
            SPEARMAN: MIN_SPEARMAN,
            TOP1: MIN_TOP1,
            UNRELATED: MAX_UNRELATED,
        },
        "training": history,
        "data": json.loads((WORK_DIR / "manifest.json").read_text()),
        "git_commit": git("rev-parse", "HEAD"),
        "git_uncommitted": git("status", "--short").splitlines(),
        "dev_metrics": dev[best],
        "test_metrics": test,
    }
    (RESULTS_DIR / "run.json").write_text(json.dumps(metadata, indent=2))
    print("TEST " + json.dumps({k: v for k, v in test.items() if k != "inputs"}))


if __name__ == "__main__":
    main()
