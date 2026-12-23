"""The searchable library: chunks, embeddings and their on-disk form."""
import json
import logging
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend import config
from backend.ingest import parse_pdf

log = logging.getLogger(__name__)


class FastEmbedder(Embeddings):
    """Local ONNX embeddings: no API key, no PyTorch, unit-length vectors."""

    def __init__(self, model: str = config.EMBED_MODEL, path: str | None = config.EMBED_MODEL_PATH):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model, specific_model_path=path)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._unit(self._model.embed(texts, batch_size=32))

    def embed_query(self, text: str) -> list[float]:
        return self._unit(self._model.query_embed([text]))[0]

    @staticmethod
    def _unit(vectors) -> list[list[float]]:
        matrix = np.array(list(vectors), dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return (matrix / np.clip(norms, 1e-9, None)).tolist()


@lru_cache(maxsize=1)
def default_embedder() -> FastEmbedder:
    return FastEmbedder()


@dataclass
class DocumentInfo:
    doc_id: str
    name: str
    pages: int
    chunks: int
    chapters: dict[int, str]


class Library:
    """Immutable by convention: `add` returns a new library, so readers never see half an update."""

    def __init__(self, documents=(), parents=(), children=(), matrix=None):
        self.documents: list[DocumentInfo] = list(documents)
        self.parents: dict[str, Document] = {p.metadata["parent_id"]: p for p in parents}
        self.children: list[Document] = list(children)
        self.matrix = matrix if matrix is not None else np.zeros((0, 0), dtype=np.float32)

    def add(self, data: bytes, name: str, embedder: Embeddings) -> tuple["Library", DocumentInfo]:
        parsed = parse_pdf(data, name)
        for existing in self.documents:
            if existing.doc_id == parsed.doc_id:
                return self, existing
        vectors = np.array(
            embedder.embed_documents([c.page_content for c in parsed.children]), dtype=np.float32
        )
        info = DocumentInfo(
            parsed.doc_id, name, parsed.pages, len(parsed.children), parsed.chapters
        )
        return Library(
            [*self.documents, info],
            [*self.parents.values(), *parsed.parents],
            [*self.children, *parsed.children],
            np.vstack([self.matrix, vectors]) if len(self.children) else vectors,
        ), info

    def select(self, doc_ids: list[str] | None = None, chapter: int | None = None) -> "Library":
        """The part of the library that a request may search."""

        def wanted(doc: Document) -> bool:
            meta = doc.metadata
            return (not doc_ids or meta["doc_id"] in doc_ids) and (
                chapter is None or meta["chapter"] == chapter
            )

        keep = [i for i, child in enumerate(self.children) if wanted(child)]
        return Library(
            [d for d in self.documents if not doc_ids or d.doc_id in doc_ids],
            [p for p in self.parents.values() if wanted(p)],
            [self.children[i] for i in keep],
            self.matrix[keep] if keep else None,
        )

    def save(self, folder: Path = config.STORAGE_DIR) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        payload = {
            "embed_model": config.EMBED_MODEL,
            "documents": [asdict(d) for d in self.documents],
            "parents": [[p.page_content, p.metadata] for p in self.parents.values()],
            "children": [[c.page_content, c.metadata] for c in self.children],
        }
        # Write then rename, so a crash cannot leave a half-written index behind.
        tmp = folder / "library.json.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        with open(folder / "embeddings.npy.tmp", "wb") as handle:
            np.save(handle, self.matrix.astype(np.float16))
        os.replace(folder / "embeddings.npy.tmp", folder / "embeddings.npy")
        os.replace(tmp, folder / "library.json")

    @classmethod
    def load(cls, folder: Path = config.STORAGE_DIR, embedder: Embeddings | None = None) -> "Library":
        if not (folder / "library.json").exists():
            return cls()
        payload = json.loads((folder / "library.json").read_text(encoding="utf-8"))
        documents = [
            DocumentInfo(**{**d, "chapters": {int(k): v for k, v in d["chapters"].items()}})
            for d in payload["documents"]
        ]
        parents = [Document(text, metadata=meta) for text, meta in payload["parents"]]
        children = [Document(text, metadata=meta) for text, meta in payload["children"]]
        matrix = None
        if (folder / "embeddings.npy").exists():
            matrix = np.load(folder / "embeddings.npy", allow_pickle=False).astype(np.float32)
        stale = payload["embed_model"] != config.EMBED_MODEL
        if children and (stale or matrix is None or len(matrix) != len(children)):
            log.warning("Stored embeddings do not match %s; re-embedding.", config.EMBED_MODEL)
            embedder = embedder or default_embedder()
            matrix = np.array(
                embedder.embed_documents([c.page_content for c in children]), dtype=np.float32
            )
        return cls(documents, parents, children, matrix)
