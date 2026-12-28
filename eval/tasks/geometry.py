from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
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

SAMPLE_ENGLISH_SENTENCES: list[str] = [
    "The municipality decided to build a new cycle path along the river.",
    "Researchers at the university have published a new study about sleep.",
    "The train to the central station is ten minutes late.",
    "We cooked dinner with lentils, garlic and roasted cauliflower.",
    "The library is open until eight o'clock on weekdays.",
    "The price of electricity has varied greatly during the winter.",
    "The dog runs happily in the park after the ball.",
    "The report shows that more people are choosing public transport to work.",
    "The children read a book before it was time to sleep.",
    "The company launched a new version of its app this morning.",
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


def plot_embedding_geometry(
    model: SentenceTransformer,
    sentences: list[str],
    title: str,
    out: Path,
    batch_size: int = 64,
) -> None:
    embeddings = np.asarray(
        model.encode(
            sentences,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(sentences):
        raise ValueError("Expected one embedding vector per sentence.")
    if min(embeddings.shape) < 2:
        raise ValueError("2D PCA requires at least two sentences and dimensions.")

    centered = embeddings - embeddings.mean(axis=0)
    _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    coordinates = centered @ components[:2].T
    variance = singular_values**2
    explained = variance[:2] / variance.sum() if variance.sum() else np.zeros(2)

    figure = plt.figure(figsize=(14, 8))
    axes = figure.add_subplot(121)
    axes.scatter(*coordinates.T, color="teal", s=45)
    coordinate_range = np.ptp(coordinates, axis=0)
    coordinate_range[coordinate_range == 0] = 1
    for index, (x_coord, y_coord) in enumerate(coordinates, start=1):
        distances = np.linalg.norm(
            (coordinates[: index - 1] - coordinates[index - 1]) / coordinate_range,
            axis=1,
        )
        nearby_count = int(np.count_nonzero(distances < 0.04))
        axes.annotate(
            str(index),
            (x_coord, y_coord),
            xytext=(5, 5 + 14 * nearby_count),
            textcoords="offset points",
            fontsize=9,
        )
    axes.set_xlabel(f"PC1 ({explained[0]:.1%})")
    axes.set_ylabel(f"PC2 ({explained[1]:.1%})")
    axes.set_title(title)
    legend = figure.add_subplot(122)
    legend.axis("off")
    legend.text(
        0,
        1,
        "\n\n".join(f"{index}. {text}" for index, text in enumerate(sentences, 1)),
        va="top",
        wrap=True,
        fontsize=9,
    )
    figure.suptitle("Normalized sentence embeddings, independent PCA projection")
    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"Embedding plot saved to {out}")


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
