import re

import numpy as np
from rank_bm25 import BM25Plus
from sentence_transformers import SentenceTransformer

MODEL_ID = "mongosaurusrex/abacus-swebert"
QUERY = "VPN-anslutningen hemifrån misslyckas. Engångskoden avvisas vid inloggning."

DOCUMENTS = [
    {
        "title": "VPN-anslutning och inloggning",
        "text": "Felsökning av VPN-anslutning hemifrån, inloggning och engångskoder för distansarbete.",
    },
    {
        "title": "Skärmproblem med faktureringsprogrammet",
        "text": "Datorskärmen flimrar när faktureringsprogrammet startas. Kontakta IT-support.",
    },
    {
        "title": "Kreditera felaktig kundfaktura",
        "text": "Så rapporterar du fel belopp på en kundfaktura och begär en kredit.",
    },
    {
        "title": "Misstänkt nätfiske",
        "text": "Rapportera misstänkta mejl, skadliga länkar och försök att stjäla lösenord.",
    },
    {
        "title": "Boka tjänsteresa",
        "text": "Information om att boka flyg, hotell och andra kostnader för tjänsteresor.",
    },
    {
        "title": "Passerkort till kontoret",
        "text": "Beställ ett nytt passerkort eller få hjälp med behörighet till kontoret.",
    },
    {
        "title": "Kvartalsrapport för försäljning",
        "text": "Begär en analysrapport över försäljning och resultat för det senaste kvartalet.",
    },
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def average_ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and np.isclose(
            scores[order[start]], scores[order[stop]], rtol=1e-10, atol=1e-12
        ):
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2
        start = stop
    return ranks


def main() -> None:
    corpus_tokens = [
        tokenize(document["title"] + " " + document["text"]) for document in DOCUMENTS
    ]
    bm25 = BM25Plus(corpus_tokens)
    bm25_scores = bm25.get_scores(tokenize(QUERY))

    model = SentenceTransformer(MODEL_ID)
    texts = [QUERY] + [
        document["title"] + ". " + document["text"] for document in DOCUMENTS
    ]
    vectors = model.encode(texts, normalize_embeddings=True)
    semantic_scores = vectors[1:] @ vectors[0]

    bm25_rank = average_ranks(bm25_scores)
    semantic_rank = average_ranks(semantic_scores)

    rrf_scores = 1 / (60 + bm25_rank) + 1 / (60 + semantic_rank)
    fused_order = np.argsort(rrf_scores)[::-1]

    print(f"Sökfråga: {QUERY}\n")
    print("Hybridresultat (BM25 + semantisk likhet, Reciprocal Rank Fusion):")
    for index in fused_order:
        document = DOCUMENTS[index]
        print(
            f"{rrf_scores[index]:.5f} | {document['title']} "
            f"(BM25-rang {bm25_rank[index]}, semantisk rang {semantic_rank[index]}, "
            f"cosinus={semantic_scores[index]:.3f})"
        )
        print(f"  {document['text']}")


if __name__ == "__main__":
    main()
