import pytest

from langchain_core.documents import Document

from backend.graph import QuizPipeline, quote_page, same_answer, structural_problem
from backend.models import QuizRequest
from tests.conftest import ScriptedLLM, draft

GOOD, WRONG_KEY = [("Dry ice", True)], [("Steam", True)]


def run(library, embedder, llm, **request):
    request = {"topic": "dry ice", "num_questions": 1, **request}
    return QuizPipeline(library, embedder, None, llm).run(QuizRequest(**request))


def test_happy_path_returns_a_cited_question(library, embedder):
    quiz = run(library, embedder, ScriptedLLM([[draft()]], [GOOD]))
    question = quiz.questions[0]
    assert question.answer in question.options and len(question.options) == 4
    assert question.source.section == "1.2 Sublimation" and question.source.page == 2
    assert quiz.message == ""


def test_solver_never_sees_the_answer_key(library, embedder):
    llm = ScriptedLLM([[draft(explanation="SECRET")]], [GOOD])
    run(library, embedder, llm)
    exam = next(text for name, text in llm.calls if name == "Solutions")
    assert "SECRET" not in exam and "correct" not in exam.lower()


def test_wrong_answer_key_is_rejected_and_redrafted(library, embedder):
    llm = ScriptedLLM([[draft()], [draft(question="Dry ice is which substance?")]], [WRONG_KEY, GOOD])
    quiz = run(library, embedder, llm)
    assert [q.question for q in quiz.questions] == ["Dry ice is which substance?"]


def test_gives_up_with_a_message_instead_of_looping(library, embedder):
    llm = ScriptedLLM([[draft()]], [WRONG_KEY])
    quiz = run(library, embedder, llm)
    assert quiz.questions == [] and "0 of 1" in quiz.message
    assert sum(name == "DraftQuiz" for name, _ in llm.calls) == 3


def test_uncovered_topic_is_declined_after_one_rewrite(library, embedder):
    llm = ScriptedLLM([[draft()]], [GOOD], grades=())
    quiz = run(library, embedder, llm, topic="French revolution")
    assert quiz.questions == [] and "do not seem to cover" in quiz.message
    assert [name for name, _ in llm.calls] == ["SearchQueries", "PassageGrade"] * 2


@pytest.mark.parametrize("change", [
    {"source_id": "S9"},
    {"quote": "Dry ice was invented in Paris in 1835 by a chemist."},
    {"options": ["Dry ice", "dry ice", "Steam", "Frost"]},
    {"answer": "Snow"},
    {"type": "fill_blank", "question": "No blank here", "options": []},
])
def test_malformed_or_ungrounded_drafts_are_caught(library, change):
    passages = {"S1": list(library.parents.values())[1]}
    assert structural_problem(draft(), passages) is None
    assert structural_problem(draft(**change), passages)


def test_quote_is_cited_on_its_own_page():
    text = "The first page ends here. The second page says water boils."
    passage = Document(text, metadata={"page": 8, "page_breaks": [[9, 26]]})
    assert quote_page("The first page ends here.", passage) == 8
    assert quote_page("The second page says water boils.", passage) == 9


def test_same_answer_forgives_spelling_not_meaning():
    assert same_answer("Mitochondria", "mitochondria.")
    assert not same_answer("osmosis", "diffusion")
    assert not same_answer("", "")


@pytest.mark.parametrize("topic, message", [("Chapter 40", "no chapter 40"), ("Chapter 1", "")])
def test_chapter_requests_use_metadata(library, embedder, topic, message):
    library.documents[0].chapters = {1: "Matter"}
    for doc in library.children + list(library.parents.values()):
        doc.metadata.update(chapter=1, chapter_title="Matter")
    llm = ScriptedLLM([[draft(source_id="S2")]], [GOOD])
    quiz = run(library, embedder, llm, topic=topic)
    assert message in quiz.message
    assert "SearchQueries" not in [name for name, _ in llm.calls]


def test_empty_library_asks_for_a_pdf(embedder):
    from backend.library import Library
    assert "Add a PDF" in run(Library(), embedder, ScriptedLLM([[]], [[]])).message
