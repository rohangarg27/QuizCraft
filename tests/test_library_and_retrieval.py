import json

import numpy as np

from backend.library import Library
from backend.retrieval import HybridSearch, tokenize
from tests.conftest import make_pdf, lines_of


def test_search_returns_the_right_parent_passage(library, embedder):
    best = HybridSearch(library, embedder).search(["what is dry ice"])[0]
    assert best.metadata["section"] == "1.2 Sublimation"


def test_adding_a_document_keeps_the_earlier_ones(library, embedder, notes_pdf):
    other = make_pdf([lines_of("Gravity pulls every object towards the centre of the earth. " * 5)])
    both, _ = library.add(other, "gravity.pdf", embedder)
    assert [d.name for d in both.documents] == ["notes.pdf", "gravity.pdf"]
    assert len(both.matrix) == len(both.children)
    assert both.add(notes_pdf, "again.pdf", embedder)[0] is both  # same bytes: no duplicate
    only = both.select([both.documents[1].doc_id])
    assert {p.metadata["source"] for p in only.parents.values()} == {"gravity.pdf"}


def test_library_survives_a_round_trip(library, tmp_path, embedder):
    library.save(tmp_path)
    loaded = Library.load(tmp_path)
    assert loaded.documents == library.documents
    assert np.allclose(loaded.matrix, library.matrix, atol=1e-3)


def test_changing_the_embedding_model_triggers_reembedding(library, tmp_path, embedder):
    library.save(tmp_path)
    path = tmp_path / "library.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "embed_model": "old"}))
    np.save(tmp_path / "embeddings.npy", np.zeros((len(library.children), 3)))
    assert np.allclose(Library.load(tmp_path, embedder).matrix, library.matrix, atol=1e-3)


def test_tokenizer_folds_plurals_and_drops_stopwords():
    assert tokenize("What are the tissues of bodies?") == ["tissue", "body"]
