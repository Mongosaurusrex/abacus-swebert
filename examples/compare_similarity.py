import argparse

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "mongosaurusrex/abacus-swebert"

PAIRS = [
    (
        "Stockholm är Sveriges huvudstad.",
        "Sveriges huvudstad heter Stockholm.",
    ),
    (
        "Tåget till Malmö är försenat.",
        "Tåget till Malmö anländer senare än planerat.",
    ),
    (
        "Tåget till Malmö är försenat.",
        "Jag bakade bröd med rågmjöl i går.",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Swedish sentence pairs with cosine similarity."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = SentenceTransformer(str(args.model))
    sentences = list(dict.fromkeys(sentence for pair in PAIRS for sentence in pair))
    vectors = model.encode(sentences, normalize_embeddings=True)
    embedding_by_sentence = dict(zip(sentences, vectors))

    for first, second in PAIRS:
        similarity = float(
            np.dot(embedding_by_sentence[first], embedding_by_sentence[second])
        )
        print(f"Cosine similarity: {similarity:.3f}")
        print(f"  A: {first}")
        print(f"  B: {second}")


if __name__ == "__main__":
    main()
