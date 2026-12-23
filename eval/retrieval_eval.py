"""Compare retrieval set-ups on the textbook. Needs no API key.

    python -m eval.retrieval_eval --pdf data/sci_9.pdf

A hit means that the evidence phrase is inside one of the returned passages.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

from backend.library import Library, default_embedder
from backend.retrieval import DenseRetriever, HybridSearch, KeywordRetriever, default_reranker


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.]+", text.lower().replace("- ", "-")))


def legacy(pdf: Path, embedder):
    """The original design: 500-word windows, dense search only."""
    words = " ".join(p.get_textpage().get_text_range() for p in pdfium.PdfDocument(pdf)).split()
    chunks = [" ".join(words[i : i + 500]) for i in range(0, len(words), 500)]
    matrix = np.array(embedder.embed_documents(chunks), dtype=np.float32)
    return lambda q: [chunks[i] for i in np.argsort(-(matrix @ np.array(embedder.embed_query(q))))[:6]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, default=Path("data/sci_9.pdf"))
    parser.add_argument("--misses", action="store_true", help="print what the full set-up missed")
    args = parser.parse_args()

    embedder = default_embedder()
    library, _ = Library().add(args.pdf.read_bytes(), args.pdf.name, embedder)
    golden = json.loads((Path(__file__).parent / "golden.json").read_text(encoding="utf-8"))

    book = norm(" ".join(p.page_content for p in library.parents.values()))
    for item in golden:
        if norm(item["evidence"]) not in book:
            raise SystemExit(f"Evidence is not in the parsed book: {item['evidence']}")

    def parents(children):
        ids = dict.fromkeys(c.metadata["parent_id"] for c in children)
        return [library.parents[i].page_content for i in ids][:6]

    hybrid = HybridSearch(library, embedder)
    sparse, dense = hybrid.ensemble.retrievers
    assert isinstance(sparse, KeywordRetriever) and isinstance(dense, DenseRetriever)
    systems = {
        "Original (500-word chunks, dense)": legacy(args.pdf, embedder),
        "New chunks, BM25 only": lambda q: parents(sparse.invoke(q)),
        "New chunks, dense only": lambda q: parents(dense.invoke(q)),
        "New chunks, hybrid": lambda q: [d.page_content for d in hybrid.search([q])],
    }
    if reranker := default_reranker():
        full = HybridSearch(library, embedder, reranker)
        systems["New chunks, hybrid + reranker"] = lambda q: [d.page_content for d in full.search([q])]

    print(f"{len(golden)} questions\n")
    print(f"{'':36}{'hit@1':>7}{'hit@3':>7}{'hit@6':>7}{'MRR':>7}{'words@3':>9}")
    for name, search in systems.items():
        ranks, words = [], []
        for item in golden:
            results = search(item["q"])
            words.append(sum(len(r.split()) for r in results[:3]))
            needle = norm(item["evidence"])
            ranks.append(next((i for i, r in enumerate(results, 1) if needle in norm(r)), None))
        cells = [sum(r is not None and r <= k for r in ranks) / len(ranks) for k in (1, 3, 6)]
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        print(f"{name:36}" + "".join(f"{c:>7.0%}" for c in cells) + f"{mrr:>7.2f}{np.mean(words):>9.0f}")
    if args.misses:
        print("\nNot in the top 3:", *[g["q"] for g, r in zip(golden, ranks) if not r or r > 3], sep="\n- ")


if __name__ == "__main__":
    main()
