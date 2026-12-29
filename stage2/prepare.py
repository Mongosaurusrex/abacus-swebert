import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer

from data_loaders import load_europarl_en_sv, load_opus100_en_sv
from data_loaders._common import clean_str
from stage2 import ROOT, TEACHER, WORK_DIR

MAX_ROWS_PER_CORPUS = None
VAL_ROWS = 5_000
SHARD_ROWS = 2_048
SEED = 42


def sha256(path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def eval_sentences() -> set[str]:
    found = set()
    for path in (ROOT / "data/eval").glob("*.parquet"):
        for row in pq.read_table(path).to_pylist():
            for name in ("sentence_1", "sentence_2", "question"):
                if name in row:
                    found.add(clean_str(row[name]).casefold())
            for answer in row.get("candidate_answers") or []:
                found.add(clean_str(answer).casefold())
    if not found:
        raise SystemExit("No SuperLIM sentences found to exclude from training.")
    return found


def materialize() -> dict:
    excluded = eval_sentences()
    seen, pairs = set(), []
    counts = {"raw": {}, "empty": 0, "duplicate": 0, "eval_overlap": 0}
    for name, load in (
        ("europarl", load_europarl_en_sv),
        ("opus100", load_opus100_en_sv),
    ):
        path = WORK_DIR / "raw" / f"{name}_en_sv.parquet"
        load(out_path=path, max_rows=MAX_ROWS_PER_CORPUS, seed=SEED)
        table = pq.read_table(path)
        counts["raw"][name] = table.num_rows
        for row in table.to_pylist():
            en, sv = clean_str(row["en"]), clean_str(row["sv"])
            if not en or not sv:
                counts["empty"] += 1
            elif (en, sv) in seen:
                counts["duplicate"] += 1
            elif sv.casefold() in excluded:
                counts["eval_overlap"] += 1
            else:
                seen.add((en, sv))
                pairs.append((en, sv))

    order = np.random.default_rng(SEED).permutation(len(pairs))
    # row_id is also the row index into teacher_embs.npy; val rows come first.
    for name, start, stop in (("val", 0, VAL_ROWS), ("train", VAL_ROWS, len(pairs))):
        rows = [pairs[i] for i in order[start:stop]]
        pq.write_table(
            pa.table(
                {
                    "row_id": range(start, stop),
                    "en": [en for en, _ in rows],
                    "sv": [sv for _, sv in rows],
                }
            ),
            WORK_DIR / f"{name}.parquet",
        )
    return counts


def read_pairs() -> pa.Table:
    return pa.concat_tables(
        pq.read_table(WORK_DIR / f"{name}.parquet") for name in ("val", "train")
    )


def encode(teacher, texts: list[str], data_hash: str):
    path = WORK_DIR / "teacher_embs.npy"
    progress = WORK_DIR / "encode_progress.json"
    done = 0
    if path.exists() and progress.exists():
        state = json.loads(progress.read_text())
        if state["data_hash"] == data_hash:
            done = state["rows_done"]
    if done:
        print(f"Resuming teacher encoding at row {done}", flush=True)
        targets = np.load(path, mmap_mode="r+")
    else:
        targets = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float32, shape=(len(texts), 768)
        )
    for start in range(done, len(texts), SHARD_ROWS):
        batch = texts[start : start + SHARD_ROWS]
        targets[start : start + len(batch)] = teacher.encode(
            batch, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        targets.flush()
        state = {"data_hash": data_hash, "rows_done": start + len(batch)}
        progress.write_text(json.dumps(state))
        print(f"Encoded {start + len(batch)}/{len(texts)}", flush=True)
    return path


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    counts_path = WORK_DIR / "counts.json"
    if not counts_path.exists():
        counts_path.write_text(json.dumps(materialize()))
    (WORK_DIR / "manifest.json").unlink(missing_ok=True)

    hashes = {name: sha256(WORK_DIR / f"{name}.parquet") for name in ("train", "val")}
    pairs = read_pairs()
    english, swedish = pairs["en"].to_pylist(), pairs["sv"].to_pylist()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    teacher = SentenceTransformer(TEACHER, device=device)
    path = encode(teacher, english, hashes["train"] + hashes["val"])

    targets = np.load(path, mmap_mode="r")
    if not len(swedish) == len(targets) or targets.shape != (len(english), 768):
        raise SystemExit(f"GATE FAILED: {len(swedish)} texts, {targets.shape} targets")
    if pairs["row_id"].to_pylist() != list(range(len(targets))):
        raise SystemExit("GATE FAILED: row_id does not match target order")
    norms = np.concatenate(
        [
            np.linalg.norm(targets[i : i + SHARD_ROWS], axis=1)
            for i in range(0, len(targets), SHARD_ROWS)
        ]
    )
    if not np.isfinite(norms).all() or np.abs(norms - 1).max() > 1e-4:
        raise SystemExit("GATE FAILED: non-finite or non-unit targets")
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(targets), 5, replace=False)
    again = teacher.encode(
        [english[i] for i in sample], batch_size=1, normalize_embeddings=True
    )
    alignment = (again * targets[sample]).sum(axis=1)
    if alignment.min() < 0.999:
        raise SystemExit(f"GATE FAILED: re-encoded cosine {alignment.tolist()}")
    left, right = rng.integers(0, len(targets), (2, 20_000))
    unrelated = float((targets[left] * targets[right]).sum(axis=1).mean())
    if unrelated > 0.3:
        raise SystemExit(f"GATE FAILED: unrelated cosine {unrelated}")

    manifest = {
        **json.loads(counts_path.read_text()),
        "rows": len(targets),
        "train_rows": len(targets) - VAL_ROWS,
        "val_rows": VAL_ROWS,
        "shape": list(targets.shape),
        "dtype": str(targets.dtype),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "reencode_cos": alignment.tolist(),
        "unrelated_cos_mean": unrelated,
        "disk_mb": {
            name: round((WORK_DIR / name).stat().st_size / 1e6, 1)
            for name in ("train.parquet", "val.parquet", "teacher_embs.npy")
        },
        "sha256": {**hashes, "teacher_embs": sha256(path)},
    }
    (WORK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("PREFLIGHT PASSED\n" + json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
