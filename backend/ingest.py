"""PDF -> clean, section-aware parent and child chunks."""
import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field

import pypdfium2 as pdfium
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend import config

TOC_LINE = re.compile(r"^Chapter\s+(\d{1,2})\s+(.+?)\s+(\d{1,4})$", re.I)
TOC_END = re.compile(r"^(?:answers|appendix|index|glossary)\b.*?(\d{1,4})", re.I)
HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,2})\s+([A-Z].*)$")
RUNNING_HEAD = re.compile(r"^(?:(\d{1,4})\s+[A-Z][A-Z ]+|[A-Z][A-Z ,?'’&-]+\s+(\d{1,4}))$")
SEPARATORS = ["\n\n", ". ", "? ", "\n", " ", ""]


class IngestError(ValueError):
    """The PDF cannot be used; the message is safe to show to the user."""


@dataclass
class ParsedDocument:
    doc_id: str
    name: str
    pages: int
    chapters: dict[int, str]
    parents: list[Document] = field(default_factory=list)
    children: list[Document] = field(default_factory=list)


def _page_lines(page) -> list[str]:
    """Lines of a page in reading order.

    PDF content streams store text in drawing order. In two-column textbooks the
    right column is often drawn first, so lines are regrouped by position.
    """
    textpage = page.get_textpage()
    count = textpage.count_chars()
    text = textpage.get_text_range() if count else ""
    plain = [line.strip() for line in text.splitlines() if line.strip()]
    if len(text) != count:  # indices would not line up with character boxes
        return plain

    lines, start = [], 0
    for raw in text.splitlines(keepends=True):
        boxes = [
            textpage.get_charbox(start + i) for i, ch in enumerate(raw) if not ch.isspace()
        ]
        start += len(raw)
        if boxes:
            left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
            middle_y = (min(b[1] for b in boxes) + max(b[3] for b in boxes)) / 2
            lines.append((left, right, middle_y, raw.strip()))

    # The gutter is the x that the fewest lines cross. It is not always the page
    # centre: books mirror their margins on odd and even pages.
    width = page.get_width()
    candidates = [width * n / 200 for n in range(80, 121)]
    crossings = [sum(line[0] < x < line[1] for line in lines) for x in candidates]
    best = [x for x, n in zip(candidates, crossings) if n == min(crossings)]
    gutter = best[len(best) // 2]

    lines = [
        ("L" if right <= gutter else "R" if left >= gutter else "F", y, line)
        for left, right, y, line in lines
    ]
    sides = Counter(side for side, _, _ in lines)
    if min(sides["L"], sides["R"]) < 5 or sides["F"] > 0.25 * len(lines):
        return plain

    # Full-width lines cut the page into bands; read each band left, then right.
    cuts = sorted((y for side, y, _ in lines if side == "F"), reverse=True)

    def key(line):
        side, y, _ = line
        band = sum(1 for cut in cuts if cut > y)
        return band, {"L": 0, "R": 1, "F": 2}[side]

    return [text for _, _, text in sorted(lines, key=key)]


def _clean(line: str) -> str:
    line = re.sub(r"[\ue000-\uf8ff]", " ", line)  # private-use glyphs from equations
    line = re.sub(r"(?:Activity[\s_]*)+(?=\d)", "Activity ", line)
    return re.sub(r"\s+", " ", line).strip()


def _dehyphenate(lines: list[str]) -> str:
    text = "\n".join(lines)
    return re.sub(r"[\x02\ufffe]\n?", "", text)


def _find_chapters(pages: list[list[str]]) -> tuple[dict[int, tuple[str, int]], int | None]:
    """Read the contents page: {number: (title, first printed page)}, end page."""
    for lines in pages[:40]:
        found = [m for m in map(TOC_LINE.match, lines) if m]
        if len(found) >= 3:
            chapters = {int(m[1]): (m[2].strip().title(), int(m[3])) for m in found}
            end = next((int(m[1]) for m in map(TOC_END.match, lines) if m), None)
            return chapters, end
    return {}, None


def _page_offset(pages: list[list[str]]) -> int | None:
    """PDF index minus printed page number, taken from the running heads."""
    votes: Counter[int] = Counter()
    for index, lines in enumerate(pages):
        for line in lines[:2] + lines[-2:]:
            if m := RUNNING_HEAD.match(line):
                votes[index - int(m[1] or m[2])] += 1
    if not votes:
        return None
    offset, count = votes.most_common(1)[0]
    return offset if count >= 3 else None


def _printed_pages(pages: list[list[str]], offset: int | None) -> list[int]:
    """Printed number of every page. PDFs can repeat or drop a page, so the offset may drift."""
    if offset is None:
        return [index + 1 for index in range(len(pages))]
    printed = []
    for index, lines in enumerate(pages):
        heads = (RUNNING_HEAD.match(line) for line in lines)
        numbers = [int(m[1] or m[2]) for m in heads if m]
        near = [n for n in numbers if abs(index - offset - n) <= 2]
        if near:
            offset = index - near[0]
        printed.append(index - offset)
    return printed


def _boilerplate(pages: list[list[str]]) -> set[str]:
    if len(pages) < 5:
        return set()
    seen = Counter(line for lines in pages for line in set(lines))
    return {line for line, n in seen.items() if n > len(pages) / 2 and len(line) > 3}


def _heading_continues(title: str, following: str) -> bool:
    if not following or following[-1] in ".,;:" or HEADING.match(following):
        return False
    if title.isupper():
        return following.isupper() and len(following) > 2 and "ACTIVITY" not in following
    return (
        len(title) > 18
        and title[-1] != "?"
        and len(following.split()) <= 4
        and following[0].isupper()
        and not following.startswith(("Activity", "Fig", "Table", "Q"))
    )


def parse_pdf(data: bytes, name: str) -> ParsedDocument:
    doc_id = hashlib.sha256(data).hexdigest()[:12]
    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise IngestError("This file is not a readable PDF (or it is password protected).") from exc
    try:
        pages = [
            [line for line in map(_clean, _dehyphenate(_page_lines(page)).splitlines()) if line]
            for page in pdf
        ]
    finally:
        pdf.close()

    if sum(len(line) for lines in pages for line in lines) < 200:
        raise IngestError("No text found. This looks like a scanned PDF; run OCR on it first.")

    toc, end = _find_chapters(pages)
    offset = _page_offset(pages) if toc else None
    if offset is None:
        toc = {}
    noise = _boilerplate(pages)
    printed_pages = _printed_pages(pages, offset)

    # Walk line by line, opening a new section at each numbered heading.
    sections: list[dict] = []
    chapter = None
    for index, lines in enumerate(pages):
        printed = printed_pages[index]
        if toc:
            current = max((n for n, (_, first) in toc.items() if first <= printed), default=None)
            if current is None or (end and printed >= end):
                continue  # front matter, answer keys
            if current != chapter:
                chapter = current
                sections.append({"chapter": chapter, "title": "Introduction", "lines": []})
        elif not sections:
            sections.append({"chapter": None, "title": "", "lines": []})

        skip = 0
        for i, line in enumerate(lines):
            if skip:
                skip -= 1
                continue
            head = RUNNING_HEAD.match(line)
            if line in noise or (head and int(head[1] or head[2]) == printed):
                continue
            heading = HEADING.match(line)
            if heading and (not toc or int(heading[1].split(".")[0]) == chapter):
                title = heading[2]
                while skip < 2 and i + skip + 1 < len(lines):
                    following = lines[i + skip + 1]
                    if not _heading_continues(title, following):
                        break
                    title += " " + following
                    skip += 1
                title = title.capitalize() if title.isupper() else title
                sections.append(
                    {"chapter": chapter, "title": f"{heading[1]} {title}", "lines": []}
                )
            elif line.lower() in {"exercise", "exercises"}:
                sections.append({"chapter": chapter, "title": "Exercises", "lines": []})
            else:
                sections[-1]["lines"].append((line, index + 1, printed))

    parsed = ParsedDocument(doc_id, name, len(pages), {n: t for n, (t, _) in toc.items()})
    _chunk(parsed, sections)
    if not parsed.children:
        raise IngestError("No usable text was found in this PDF.")
    return parsed


def _chunk(parsed: ParsedDocument, sections: list[dict]) -> None:
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.PARENT_CHARS, chunk_overlap=0, add_start_index=True,
        separators=SEPARATORS, keep_separator="end",
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHILD_CHARS, chunk_overlap=config.CHILD_OVERLAP,
        separators=SEPARATORS, keep_separator="end",
    )
    for section in sections:
        # Exercises ask questions without answering them, so they cannot ground a quiz.
        if section["title"] == "Exercises" or not section["lines"]:
            continue
        text, starts = "", []
        for line, pdf_page, printed in section["lines"]:
            starts.append((len(text), pdf_page, printed))
            text += line + " "
        chapter = section["chapter"]
        chapter_title = parsed.chapters.get(chapter, "")
        trail = " > ".join(filter(None, [chapter_title or parsed.name, section["title"]]))

        for piece in parent_splitter.create_documents([text]):
            if len(piece.page_content) < 80:
                continue
            begin = piece.metadata["start_index"]
            _, pdf_page, printed = [s for s in starts if s[0] <= begin][-1]
            finish = begin + len(piece.page_content)
            # Where later pages start inside this passage, so a quote can be cited exactly.
            breaks = sorted({
                page: offset - begin for offset, _, page in reversed(starts)
                if begin < offset < finish and page != printed
            }.items())
            parent_id = f"{parsed.doc_id}-{len(parsed.parents)}"
            metadata = {
                "parent_id": parent_id, "doc_id": parsed.doc_id, "source": parsed.name,
                "chapter": chapter, "chapter_title": chapter_title,
                "section": section["title"], "page": printed, "pdf_page": pdf_page,
            }
            parsed.parents.append(
                Document(piece.page_content, metadata={**metadata, "page_breaks": breaks})
            )
            for n, child in enumerate(child_splitter.split_text(piece.page_content)):
                # Contextual header: the chunk still says what it is about on its own.
                parsed.children.append(Document(
                    f"{trail}\n{child}", metadata={**metadata, "chunk_id": f"{parent_id}-{n}"},
                ))
