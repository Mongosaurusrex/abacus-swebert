from __future__ import annotations

from typing import Sequence

import numpy as np
from datasets import Dataset, load_dataset
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer

DATASET_CANDIDATES: tuple[tuple[str, str | None], ...] = (
    ("sprakbanken-se/superlim-2", "sweparaphrase"),
    ("sbx/superlim-2", "sweparaphrase"),
)


def _load_sweparaphrase_split(split: str) -> tuple[Dataset, str, str | None]:
    last_err: Exception | None = None
    for repo_id, config_name in DATASET_CANDIDATES:
        try:
            ds = load_dataset(repo_id, config_name, split=split)
            if isinstance(ds, Dataset):
                return ds, repo_id, config_name
        except Exception as exc:  # pragma: no cover - fallback across dataset mirrors
            last_err = exc
    raise RuntimeError(f"Could not load SweParaphrase split '{split}'") from last_err


def _pick_column(columns: Sequence[str], candidates: Sequence[str], role: str) -> str:
    for col in candidates:
        if col in columns:
            return col
    raise KeyError(
        f"Could not find {role} column in {list(columns)} (tried {list(candidates)})"
    )


def evaluate_sweparaphrase(
    model: SentenceTransformer,
    split: str = "dev",
    batch_size: int = 64,
    input_metadata: dict[str, object] | None = None,
) -> dict[str, float]:
    ds, repo_id, config_name = _load_sweparaphrase_split(split)
    cols = ds.column_names

    col_a = _pick_column(
        cols, ("sentence_1", "sentence1", "sent1", "text_a", "premise"), "sentence A"
    )
    col_b = _pick_column(
        cols, ("sentence_2", "sentence2", "sent2", "text_b", "hypothesis"), "sentence B"
    )
    col_score = _pick_column(
        cols, ("score", "label", "similarity", "gold"), "similarity score"
    )
    if input_metadata is not None:
        input_metadata.update(
            dataset=repo_id,
            config=config_name,
            split=split,
            columns={"sentence_a": col_a, "sentence_b": col_b, "score": col_score},
        )

    sents_a: list[str] = [str(x) for x in ds[col_a]]
    sents_b: list[str] = [str(x) for x in ds[col_b]]
    scores = np.asarray(ds[col_score], dtype=np.float64)

    mask = np.isfinite(scores)
    sents_a = [s for s, m in zip(sents_a, mask) if m]
    sents_b = [s for s, m in zip(sents_b, mask) if m]
    scores = scores[mask]

    unique_texts = list(dict.fromkeys(sents_a + sents_b))
    emb_matrix = model.encode(
        unique_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    emb_map = {text: emb for text, emb in zip(unique_texts, emb_matrix)}

    mat_a = np.vstack([emb_map[t] for t in sents_a])
    mat_b = np.vstack([emb_map[t] for t in sents_b])

    # Vectors are already L2-normalized, so dot product == cosine similarity
    cos_sims = np.sum(mat_a * mat_b, axis=1)

    pearson_val = float(pearsonr(cos_sims, scores).statistic)
    spearman_val = float(spearmanr(cos_sims, scores).statistic)

    prefix = f"sweparaphrase_{split}"
    return {
        f"{prefix}_pearson": round(pearson_val, 5),
        f"{prefix}_spearman": round(spearman_val, 5),
        f"{prefix}_n_pairs": int(len(scores)),
    }
