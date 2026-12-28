from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer, models

from eval.eval_suite import evaluate_suite
from eval.tasks.geometry import SAMPLE_ENGLISH_SENTENCES, plot_embedding_geometry


def main():
    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )

    word_emb = models.Transformer("KB/bert-base-swedish-cased", max_seq_length=128)
    pooling = models.Pooling(
        word_emb.get_word_embedding_dimension(), pooling_mode="mean"
    )
    raw_student = SentenceTransformer(modules=[word_emb, pooling], device=device)

    klab_sbert = SentenceTransformer("KBLab/sentence-bert-swedish-cased", device=device)

    evaluate_suite(
        raw_student,
        model_name="KB/bert-base-swedish-cased with mean pooling",
        label="baseline-student",
    )
    evaluate_suite(
        klab_sbert,
        model_name="KBLab/sentence-bert-swedish-cased",
        label="baseline-klab",
    )

    del raw_student, klab_sbert
    teacher_name = "sentence-transformers/all-mpnet-base-v2"
    teacher = SentenceTransformer(teacher_name, device=device)
    plot_embedding_geometry(
        teacher,
        SAMPLE_ENGLISH_SENTENCES,
        teacher_name,
        Path("artifacts/embedding-geometry-baseline-mpnet-english.png"),
    )


if __name__ == "__main__":
    main()
