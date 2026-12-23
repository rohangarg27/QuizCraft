import re
import zlib

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from backend.library import Library
from backend.models import (
    DraftQuestion, DraftQuiz, PassageGrade, SearchQueries, Solution, Solutions,
)

PAGES = {
    "1.1 Evaporation": "Evaporation is the change of a liquid into vapour below its boiling point. "
    "It causes cooling because the particles absorb heat from the surroundings.",
    "1.2 Sublimation": "Sublimation is the direct change of a solid into gas without passing through "
    "the liquid state. Solid carbon dioxide is known as dry ice.",
}


def make_pdf(pages: list[list[tuple[int, int, str]]]) -> bytes:
    """A minimal PDF. Each page is a list of (x, y, text), drawn in the given order."""
    objects = ["<</Type/Catalog/Pages 2 0 R>>", "", "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    kids = []
    for page in pages:
        body = "".join(f"BT /F1 9 Tf {x} {y} Td ({t}) Tj ET\n" for x, y, t in page)
        objects.append(f"<</Length {len(body)}>>stream\n{body}\nendstream")
        objects.append(
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 576 780]/Resources<</Font<</F1 3 0 R>>>>"
            f"/Contents {len(objects)} 0 R>>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<</Type/Pages/Kids[{' '.join(kids)}]/Count {len(kids)}>>"
    out, offsets = "%PDF-1.4\n", []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj{obj}endobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010} 00000 n \n" for o in offsets)
    out += f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF"
    return out.encode("latin-1")


def lines_of(text: str, x: int = 60, top: int = 700, words: int = 8):
    parts = text.split()
    chunks = [" ".join(parts[i : i + words]) for i in range(0, len(parts), words)]
    return [(x, top - 12 * i, chunk) for i, chunk in enumerate(chunks)]


@pytest.fixture
def notes_pdf() -> bytes:
    return make_pdf([[(60, 730, title), *lines_of(body)] for title, body in PAGES.items()])


class HashEmbedder(Embeddings):
    """Bag-of-words vectors: deterministic, and needs no model download."""

    def embed_query(self, text):
        vector = np.zeros(256)
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[zlib.crc32(word.encode()) % 256] += 1
        return (vector / (np.linalg.norm(vector) or 1)).tolist()

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def library(notes_pdf, embedder):
    return Library().add(notes_pdf, "notes.pdf", embedder)[0]


def draft(**changes) -> DraftQuestion:
    return DraftQuestion(**{
        "type": "mcq", "question": "What is solid carbon dioxide called?",
        "options": ["Dry ice", "Wet ice", "Steam", "Frost"], "answer": "Dry ice",
        "explanation": "It is known as dry ice.", "source_id": "S1",
        "quote": "Solid carbon dioxide is known as dry ice.", **changes,
    })


class ScriptedLLM:
    """Stands in for Gemini. Each schema maps to a list of replies; the last one repeats."""

    def __init__(self, drafts, solutions, grades=("S1",)):
        self.replies = {
            SearchQueries: [SearchQueries(queries=["dry ice"])],
            PassageGrade: [PassageGrade(relevant_ids=list(grades))],
            DraftQuiz: [DraftQuiz(questions=d) for d in drafts],
            Solutions: [Solutions(solutions=[
                Solution(number=i, answer=a, answerable=ok, single_answer=True)
                for i, (a, ok) in enumerate(s, 1)
            ]) for s in solutions],
        }
        self.calls = []

    def structured(self, schema, light=False):
        def reply(prompt):
            self.calls.append((schema.__name__, prompt.to_string()))
            queue = self.replies[schema]
            return queue.pop(0) if len(queue) > 1 else queue[0]

        return RunnableLambda(reply)
