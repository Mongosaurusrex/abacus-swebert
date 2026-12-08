from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

SAMPLE_SWEDISH_SENTENCES: list[str] = [
    "Kommunen beslutade att bygga en ny cykelväg längs ån.",
    "Forskare vid universitetet har publicerat en ny studie om sömn.",
    "Tåget mot centralstationen är försenat med tio minuter.",
    "Vi lagade middag med linser, vitlök och rostad blomkål.",
    "Biblioteket har öppet till klockan åtta på vardagar.",
    "Priset på el har varierat kraftigt under vintern.",
    "Hunden springer glatt i parken efter bollen.",
    "Rapporten visar att fler väljer kollektivtrafik till jobbet.",
    "Barnen läste en bok innan det var dags att sova.",
    "Företaget lanserade en ny version av sin app i morse.",
]

CONTRASTIVE_PAIRS: list[tuple[str, str]] = [
    ("Han vill köpa bilen idag.", "Han vill inte köpa bilen idag."),
    ("Mötet börjar klockan nio på morgonen.", "Mötet börjar klockan nio på kvällen."),
    (
        "Alla elever klarade provet utan problem.",
        "Inga elever klarade provet utan problem.",
    ),
    ("Katten sitter på bordet i köket.", "Katten sitter under bordet i köket."),
]


def evaluate_geometry(
    model: SentenceTransformer,
    batch_size: int = 64,
) -> dict[str, float]:
    all_texts = list(
        dict.fromkeys(
            SAMPLE_SWEDISH_SENTENCES
            + [a for a, _ in CONTRASTIVE_PAIRS]
            + [b for _, b in CONTRASTIVE_PAIRS]
        )
    )
    embs = model.encode(
        all_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    emb_map = {t: v for t, v in zip(all_texts, embs)}

    sample_mat = np.vstack([emb_map[t] for t in SAMPLE_SWEDISH_SENTENCES])
    sim_mat = sample_mat @ sample_mat.T
    upper_tri_indices = np.triu_indices(len(SAMPLE_SWEDISH_SENTENCES), k=1)
    unrelated_sims = sim_mat[upper_tri_indices]

    contrastive_sims = [
        float(np.dot(emb_map[a], emb_map[b])) for a, b in CONTRASTIVE_PAIRS
    ]

    return {
        "geom_unrelated_cos_mean": round(float(np.mean(unrelated_sims)), 5),
        "geom_unrelated_cos_std": round(float(np.std(unrelated_sims)), 5),
        "geom_contrastive_cos_mean": round(float(np.mean(contrastive_sims)), 5),
    }
