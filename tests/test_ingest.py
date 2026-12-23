import pytest

from backend.ingest import IngestError, parse_pdf
from tests.conftest import lines_of, make_pdf


def test_two_column_page_is_read_left_column_first():
    left = lines_of("alpha " * 60 + "endleft", x=60, words=5)
    right = lines_of("startright " + "omega " * 60, x=310, words=5)
    # The right column is drawn first, as in the NCERT textbook.
    text = parse_pdf(make_pdf([right + left]), "two.pdf").parents[0].page_content
    assert text.index("endleft") < text.index("startright")


def test_sections_and_pages_are_recorded(notes_pdf):
    parsed = parse_pdf(notes_pdf, "notes.pdf")
    assert [(p.metadata["section"], p.metadata["page"]) for p in parsed.parents] == [
        ("1.1 Evaporation", 1), ("1.2 Sublimation", 2),
    ]
    assert parsed.children[0].page_content.startswith("notes.pdf > 1.1 Evaporation\n")


def test_exercises_are_not_indexed():
    body = "Sound is a form of energy that produces a sensation of hearing in our ears. " * 3
    pdf = make_pdf([[*lines_of(body), (60, 400, "Exercises"), (60, 380, "Define echo.")]])
    assert "echo" not in " ".join(p.page_content for p in parse_pdf(pdf, "x").parents)


@pytest.mark.parametrize("data", [b"not a pdf", make_pdf([[]])])
def test_unusable_files_give_a_clear_error(data):
    with pytest.raises(IngestError):
        parse_pdf(data, "bad.pdf")


def test_running_head_is_dropped_wherever_it_lands_in_the_text():
    body = "Gravity pulls every object towards the centre of the earth with a force. " * 2
    pages = [
        make_line_page(body, f"GRAVITATION {n}") for n in range(1, 6)
    ]
    parsed = parse_pdf(make_pdf(pages), "x.pdf")
    assert "GRAVITATION" not in " ".join(p.page_content for p in parsed.parents)


def make_line_page(body, head):
    return [*lines_of(body), (60, 300, head)]
