"""Hybrid retrieval: BM25 + dense vectors -> rank fusion -> cross-encoder -> parent passages."""
import logging
import re
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

from backend import config
from backend.library import Library

log = logging.getLogger(__name__)

STOPWORDS = set(
    "a an and are as at be by can do does for from how in into is it its of on or that the "
    "their then there these they this to was we what when where which who why will with you".split()
)


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        tokens.append(word)
    return tokens


class DenseRetriever(BaseRetriever):
    """Exact cosine search. At a few thousand chunks this needs no ANN index."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    documents: list[Document]
    matrix: np.ndarray
    embedder: Embeddings
    k: int = 20

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scores = self.matrix @ np.array(self.embedder.embed_query(query), dtype=np.float32)
        return [self.documents[i] for i in np.argsort(-scores)[: self.k]]


class KeywordRetriever(BaseRetriever):
    """BM25 catches exact terms (Archimedes, 2n2, SONAR) that embeddings blur."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    documents: list[Document]
    index: BM25Okapi
    k: int = 20

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scores = self.index.get_scores(tokenize(query))
        return [self.documents[i] for i in np.argsort(-scores)[: self.k] if scores[i] > 0]


class CrossEncoderReranker(BaseDocumentCompressor):
    """Reads query and chunk together, which is far more precise than comparing vectors."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: object

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks=None
    ) -> list[Document]:
        if not documents:
            return []
        scores = list(self.model.rerank(query, [d.page_content for d in documents]))
        order = sorted(range(len(documents)), key=lambda i: -scores[i])
        return [documents[i] for i in order]


@lru_cache(maxsize=1)
def default_reranker() -> CrossEncoderReranker | None:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    try:
        return CrossEncoderReranker(
            model=TextCrossEncoder(
                config.RERANK_MODEL, specific_model_path=config.RERANK_MODEL_PATH
            )
        )
    except Exception:
        log.exception("Reranker unavailable; falling back to rank fusion order.")
        return None


class HybridSearch:
    def __init__(
        self, library: Library, embedder: Embeddings,
        reranker: BaseDocumentCompressor | None = None, candidates: int = 20,
    ):
        self.library = library
        self.reranker = reranker
        self.candidates = candidates
        self.ensemble = None
        if library.children:
            corpus = [tokenize(c.page_content) for c in library.children]
            self.ensemble = EnsembleRetriever(
                retrievers=[
                    KeywordRetriever(
                        documents=library.children, index=BM25Okapi(corpus), k=candidates
                    ),
                    DenseRetriever(
                        documents=library.children, matrix=library.matrix,
                        embedder=embedder, k=candidates,
                    ),
                ],
                weights=[0.4, 0.6],
                id_key="chunk_id",
            )

    def search(self, queries: list[str], k: int = 6) -> list[Document]:
        """Search every query, fuse, rerank against the first one, return parent passages."""
        if not self.ensemble:
            return []
        scores: dict[str, float] = {}
        by_id: dict[str, Document] = {}
        for query in queries:
            for rank, doc in enumerate(self.ensemble.invoke(query)):
                chunk_id = doc.metadata["chunk_id"]
                by_id[chunk_id] = doc
                scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)
        fused = [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]
        fused = fused[: self.candidates]
        if self.reranker:
            fused = self.reranker.compress_documents(fused, queries[0])
        parent_ids = dict.fromkeys(doc.metadata["parent_id"] for doc in fused)
        return [self.library.parents[p] for p in list(parent_ids)[:k]]
