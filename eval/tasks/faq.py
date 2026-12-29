from __future__ import annotations

from typing import Sequence

import numpy as np
from datasets import Dataset, load_dataset
from sentence_transformers import SentenceTransformer

DATASET_CANDIDATES: tuple[tuple[str, str | None], ...] = (
    ("sprakbanken-se/superlim-2", "swefaq"),
    ("sbx/superlim-2", "swefaq"),
)


def _load_swefaq_split(split: str) -> tuple[Dataset, str, str | None]:
    last_err: Exception | None = None
    for repo_id, config_name in DATASET_CANDIDATES:
        try:
            ds = load_dataset(repo_id, config_name, split=split)
            if isinstance(ds, Dataset):
                return ds, repo_id, config_name
        except Exception as exc:  # pragma: no cover - fallback across dataset mirrors
            last_err = exc
    raise RuntimeError(f"Could not load SweFAQ split '{split}'") from last_err


def _pick_column(columns: Sequence[str], candidates: Sequence[str], role: str) -> str:
    for col in candidates:
        if col in columns:
            return col
    raise KeyError(
        f"Could not find {role} column in {list(columns)} (tried {list(candidates)})"
    )


def evaluate_swefaq(
    model: SentenceTransformer,
    split: str = "dev",
    batch_size: int = 64,
    max_candidates: int = 500,
    seed: int = 42,
    input_metadata: dict[str, object] | None = None,
) -> dict[str, float | int]:
    ds, repo_id, config_name = _load_swefaq_split(split)
    cols = ds.column_names

    if input_metadata is not None:
        input_metadata.update(dataset=repo_id, config=config_name, split=split)

    if {"question", "candidate_answers", "label"}.issubset(cols):
        if input_metadata is not None:
            input_metadata.update(
                format="per_question_candidates",
                columns={
                    "question": "question",
                    "answers": "candidate_answers",
                    "label": "label",
                },
            )
        questions = [str(question).strip() for question in ds["question"]]
        candidates = [
            [str(answer).strip() for answer in answers]
            for answers in ds["candidate_answers"]
        ]
        labels = ds["label"]
        if not questions or any(
            not question
            or not answers
            or any(not answer for answer in answers)
            or not 0 <= label < len(answers)
            for question, answers, label in zip(questions, candidates, labels)
        ):
            raise ValueError(f"Invalid or empty SweFAQ examples in split '{split}'")

        unique_texts = list(
            dict.fromkeys(
                questions + [answer for answers in candidates for answer in answers]
            )
        )
        embeddings = model.encode(
            unique_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embedding_by_text = dict(zip(unique_texts, embeddings))
        ranks = []
        for question, answers, label in zip(questions, candidates, labels):
            scores = (
                np.vstack([embedding_by_text[answer] for answer in answers])
                @ embedding_by_text[question]
            )
            ranking = np.argsort(-scores)
            ranks.append(int(np.flatnonzero(ranking == label)[0]) + 1)

        prefix = f"swefaq_{split}"
        return {
            f"{prefix}_top1_acc": round(
                sum(rank == 1 for rank in ranks) / len(ranks), 5
            ),
            f"{prefix}_top5_acc": round(
                sum(rank <= 5 for rank in ranks) / len(ranks), 5
            ),
            f"{prefix}_mrr_at_10": round(
                sum(1 / rank for rank in ranks if rank <= 10) / len(ranks), 5
            ),
            f"{prefix}_n_queries": len(ranks),
            f"{prefix}_n_candidates": len(
                {answer for answers in candidates for answer in answers}
            ),
        }

    col_q = _pick_column(cols, ("question", "query", "prompt", "sent1"), "question")
    col_a = _pick_column(cols, ("answer", "passage", "response", "sent2"), "answer")
    if input_metadata is not None:
        input_metadata.update(
            format="shared_answer_pool",
            columns={"question": col_q, "answer": col_a},
            max_candidates=max_candidates,
            seed=seed,
        )

    questions: list[str] = [str(q).strip() for q in ds[col_q]]
    answers: list[str] = [str(a).strip() for a in ds[col_a]]

    valid_pairs = [(q, a) for q, a in zip(questions, answers) if q and a]
    questions = [q for q, _ in valid_pairs]
    answers = [a for _, a in valid_pairs]

    # Deduplicate answers to form a clean candidate pool, while keeping gold answer index per query
    unique_answers = list(dict.fromkeys(answers))
    if input_metadata is not None:
        input_metadata["sampling_applied"] = len(unique_answers) > max_candidates
    if len(unique_answers) > max_candidates:
        rng = np.random.default_rng(seed)
        chosen_indices = set(
            rng.choice(len(unique_answers), size=max_candidates, replace=False).tolist()
        )
        # Always include each question's own answer in the pool
        gold_needed = {a for a in answers}
        pool: list[str] = [
            ans for idx, ans in enumerate(unique_answers) if idx in chosen_indices
        ]
        pool_set = set(pool)
        for ans in gold_needed:
            if ans not in pool_set:
                pool.append(ans)
                pool_set.add(ans)
    else:
        pool = unique_answers

    ans_to_idx = {ans: idx for idx, ans in enumerate(pool)}
    gold_indices = np.array([ans_to_idx[a] for a in answers], dtype=np.int64)

    unique_questions = list(dict.fromkeys(questions))
    q_embs = model.encode(
        unique_questions,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    q_map = {q: emb for q, emb in zip(unique_questions, q_embs)}
    query_matrix = np.vstack([q_map[q] for q in questions])  # (N_q, D)

    cand_matrix = model.encode(
        pool,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )  # (N_c, D)

    sim_matrix = query_matrix @ cand_matrix.T  # (N_q, N_c)
    ranked_indices = np.argsort(-sim_matrix, axis=1)

    top1_hits = 0
    top5_hits = 0
    mrr10_sum = 0.0

    for row_ranks, gold_idx in zip(ranked_indices, gold_indices):
        if row_ranks[0] == gold_idx:
            top1_hits += 1
        if gold_idx in row_ranks[:5]:
            top5_hits += 1
        top10_list = row_ranks[:10].tolist()
        if gold_idx in top10_list:
            rank_pos = top10_list.index(gold_idx) + 1
            mrr10_sum += 1.0 / rank_pos

    n_queries = len(questions)
    prefix = f"swefaq_{split}"
    return {
        f"{prefix}_top1_acc": round(top1_hits / n_queries, 5),
        f"{prefix}_top5_acc": round(top5_hits / n_queries, 5),
        f"{prefix}_mrr_at_10": round(mrr10_sum / n_queries, 5),
        f"{prefix}_n_queries": n_queries,
        f"{prefix}_n_candidates": len(pool),
    }
