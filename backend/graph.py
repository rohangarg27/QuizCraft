"""Corrective, self-checking RAG as a LangGraph state machine.

route -> chapter ---------------------------------> generate -> verify -> done
      -> expand -> retrieve -> grade --(relevant)-----^  ^---------|  (too few survived)
           ^--------------------|  (nothing relevant: rewrite once, then decline)
"""
import random
import re
from difflib import SequenceMatcher
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from backend import llm as prompts
from backend.library import Library
from backend.models import (
    DraftQuestion, DraftQuiz, PassageGrade, Question, QuizRequest, QuizResponse, SearchQueries,
    Solutions, Source,
)
from backend.retrieval import HybridSearch

MAX_SEARCHES = 2
MAX_DRAFTS = 3
CHAPTER = re.compile(r"\b(?:chapter|chap|ch|unit|lesson)\.?\s*(\d{1,2})\b", re.I)


class State(TypedDict, total=False):
    request: QuizRequest
    chapter: int | None
    topic: str
    queries: list[str]
    passages: list[Document]
    searches: int
    drafts: list[DraftQuestion]
    rounds: int
    questions: list[Question]
    message: str
    trace: list[str]


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def same_answer(a: str, b: str) -> bool:
    a, b = normalize(a), normalize(b)
    return bool(a) and (a == b or SequenceMatcher(None, a, b).ratio() >= 0.85)


def quote_support(quote: str, passage: str) -> float:
    """Share of the quote's word trigrams that really occur in the passage."""
    words, body = normalize(quote).split(), f" {normalize(passage)} "
    if len(words) < 3:
        return 0.0
    grams = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
    return sum(f" {gram} " in body for gram in grams) / len(grams)


def structural_problem(draft: DraftQuestion, passages: dict[str, Document]) -> str | None:
    """Checks that need no LLM. Returns why the draft is unusable, or None."""
    if draft.source_id not in passages:
        return "cites a passage that does not exist"
    if quote_support(draft.quote, passages[draft.source_id].page_content) < 0.7:
        return "quote is not in the source"
    options = [o.strip().lower() for o in draft.options]
    if draft.type == "fill_blank":
        return None if "__" in draft.question and draft.answer.strip() else "malformed blank"
    if draft.type == "true_false" and sorted(options) != ["false", "true"]:
        return "malformed true/false"
    if draft.type == "mcq" and (len(options) != 4 or len(set(options)) != 4):
        return "needs four distinct options"
    if draft.answer.strip().lower() not in options:
        return "answer is not one of the options"
    return None


def _label(passages: list[Document]) -> dict[str, Document]:
    return {f"S{i}": p for i, p in enumerate(passages, start=1)}


def _render(passages: list[Document]) -> str:
    return "\n\n".join(
        f'<passage id="{key}" section="{p.metadata["section"]}">\n{p.page_content}\n</passage>'
        for key, p in _label(passages).items()
    )


def _spread(items: list, count: int) -> list:
    if len(items) <= count:
        return items
    return [items[int(i * len(items) / count)] for i in range(count)]


class QuizPipeline:
    def __init__(self, library: Library, embedder, reranker, llm):
        self.library, self.embedder, self.reranker, self.llm = library, embedder, reranker, llm
        self.graph = self._build()

    def _ask(self, prompt, schema, **values):
        result = (prompt | self.llm.structured(schema)).invoke(values)
        if result is None:
            raise RuntimeError("The model returned no usable output.")
        return result

    def _build(self):
        graph = StateGraph(State)
        for name in ("route", "chapter", "expand", "retrieve", "grade", "generate", "verify"):
            graph.add_node(f"{name}_step", getattr(self, f"_{name}"))
        graph.add_edge(START, "route_step")
        graph.add_conditional_edges("route_step", self._after_route,
                                    ["chapter_step", "expand_step", END])
        graph.add_edge("chapter_step", "generate_step")
        graph.add_edge("expand_step", "retrieve_step")
        graph.add_edge("retrieve_step", "grade_step")
        graph.add_conditional_edges("grade_step", self._after_grade,
                                    ["generate_step", "expand_step", END])
        graph.add_edge("generate_step", "verify_step")
        graph.add_conditional_edges("verify_step", self._after_verify, ["generate_step", END])
        return graph.compile()

    def run(self, request: QuizRequest) -> QuizResponse:
        state = self.graph.invoke(
            {"request": request, "trace": [], "questions": [], "searches": 0, "rounds": 0}
        )
        questions = state["questions"][: request.num_questions]
        message = state.get("message", "")
        if not message and len(questions) < request.num_questions:
            message = (
                f"Only {len(questions)} of {request.num_questions} questions passed the checks. "
                "Try a broader topic."
            )
        return QuizResponse(
            topic=request.topic, questions=questions, message=message, trace=state["trace"]
        )

    # --- Routing: "chapter 9" is a metadata filter, not a semantic query ---

    def _route(self, state: State) -> State:
        request = state["request"]
        topic = request.topic.strip()
        scope = self.library.select(request.doc_ids)
        if not scope.children:
            return {"topic": "", "message": "Add a PDF first: there is nothing to search yet."}

        known = {n: title for d in scope.documents for n, title in d.chapters.items()}
        chapter, rest = None, topic
        if known and (match := CHAPTER.search(topic)):
            chapter = int(match[1])
            if chapter not in known:
                return {"topic": "", "message": f"There is no chapter {chapter} in this book."}
            rest = re.sub(r"^[\s:,.–-]+|[\s:,.–-]+$", "", CHAPTER.sub("", topic))
        for number, title in known.items():
            if normalize(rest) == normalize(title) and chapter in (None, number):
                chapter, rest = number, ""
        note = f"Scope: chapter {chapter}, {known[chapter]}" if chapter else "Scope: whole library"
        return {"chapter": chapter, "topic": rest, "trace": [note]}

    @staticmethod
    def _after_route(state: State) -> str:
        if state.get("message"):
            return END
        return "expand_step" if state["topic"] else "chapter_step"

    def _chapter(self, state: State) -> State:
        """A whole chapter: sample it evenly so the quiz covers all of it."""
        request = state["request"]
        scope = self.library.select(request.doc_ids, state["chapter"])
        parents = [p for p in scope.parents.values() if len(p.page_content) > 300]
        parents = parents or list(scope.parents.values())
        passages = _spread(parents, max(8, request.num_questions + 3))
        return {
            "topic": passages[0].metadata["chapter_title"], "passages": passages,
            "trace": state["trace"] + [f"Sampled {len(passages)} passages across the chapter"],
        }

    # --- Corrective retrieval ---

    def _expand(self, state: State) -> State:
        hint = ""
        if state["searches"]:
            hint = (
                "These queries found nothing relevant, so try synonyms or the broader concept: "
                + "; ".join(state["queries"])
            )
        found = self._ask(prompts.EXPAND, SearchQueries, topic=state["topic"], hint=hint)
        queries = [state["topic"], *(q for q in found.queries[:4] if q.strip())]
        return {"queries": queries, "trace": state["trace"] + ["Searched: " + " | ".join(queries)]}

    def _retrieve(self, state: State) -> State:
        request = state["request"]
        scope = self.library.select(request.doc_ids, state["chapter"])
        search = HybridSearch(scope, self.embedder, self.reranker)
        passages = search.search(state["queries"], k=max(6, min(10, request.num_questions + 2)))
        return {"passages": passages, "searches": state["searches"] + 1}

    def _grade(self, state: State) -> State:
        labelled = _label(state["passages"])
        grade = self._ask(
            prompts.GRADE, PassageGrade, topic=state["topic"], passages=_render(state["passages"])
        )
        chosen = set(grade.relevant_ids)
        kept = [p for key, p in labelled.items() if key in chosen]
        update: State = {
            "passages": kept,
            "trace": state["trace"] + [f"Kept {len(kept)} of {len(labelled)} passages as relevant"],
        }
        if not kept and state["searches"] >= MAX_SEARCHES:
            update["message"] = (
                f"Your documents do not seem to cover “{state['request'].topic}”, so no quiz was "
                "written. Try another topic or add a PDF that covers it."
            )
        return update

    @staticmethod
    def _after_grade(state: State) -> str:
        if state.get("message"):
            return END
        return "generate_step" if state["passages"] else "expand_step"

    # --- Generation with verification ---

    def _generate(self, state: State) -> State:
        request = state["request"]
        missing = request.num_questions - len(state["questions"])
        avoid = "\n".join(f"- {q.question}" for q in state["questions"])
        quiz = self._ask(
            prompts.GENERATE, DraftQuiz,
            topic=state["topic"], difficulty=request.difficulty,
            count=missing + (missing + 3) // 4,  # spares, since some will be rejected
            types=", ".join(request.question_types),
            avoid=f"Do not repeat these questions:\n{avoid}" if avoid else "",
            passages=_render(state["passages"]),
        )
        return {"drafts": quiz.questions, "rounds": state["rounds"] + 1}

    def _verify(self, state: State) -> State:
        """Keep a question only if a solver who cannot see the key reaches the same answer."""
        request, passages = state["request"], _label(state["passages"])
        seen = [normalize(q.question) for q in state["questions"]]
        candidates: list[DraftQuestion] = []
        for draft in state["drafts"]:
            text = normalize(draft.question)
            if draft.type not in request.question_types or structural_problem(draft, passages):
                continue
            if any(SequenceMatcher(None, text, other).ratio() > 0.9 for other in seen):
                continue
            seen.append(text)
            candidates.append(draft)

        accepted = list(state["questions"])
        if candidates:
            exam = "\n\n".join(
                f"Question {i}: {d.question}\n"
                + (f"Options: {' | '.join(d.options)}\n" if d.options else "")
                + f"<passage>\n{passages[d.source_id].page_content}\n</passage>"
                for i, d in enumerate(candidates, start=1)
            )
            solved = self._ask(prompts.SOLVE, Solutions, questions=exam)
            solutions = {s.number: s for s in solved.solutions}
            for i, draft in enumerate(candidates, start=1):
                solution = solutions.get(i)
                if (
                    solution and solution.answerable and solution.single_answer
                    and same_choice(draft, solution.answer)
                ):
                    accepted.append(_finish(draft, passages[draft.source_id]))
        kept = len(accepted) - len(state["questions"])
        return {
            "questions": accepted,
            "trace": state["trace"]
            + [f"Drafted {len(state['drafts'])} questions, {kept} passed the checks"],
        }

    @staticmethod
    def _after_verify(state: State) -> str:
        enough = len(state["questions"]) >= state["request"].num_questions
        return END if enough or state["rounds"] >= MAX_DRAFTS else "generate_step"


def same_choice(draft: DraftQuestion, answer: str) -> bool:
    """Options can differ by one character (20 m, 200 m), so only free text is matched loosely."""
    if draft.type == "fill_blank":
        return same_answer(draft.answer, answer)
    return draft.answer.strip().lower() == answer.strip().lower()


def quote_page(quote: str, passage: Document) -> int:
    """The page a quote is on; a passage can run over a page break."""
    page = passage.metadata["page"]
    body = passage.page_content.lower()
    words = quote.lower().split()
    position = next(
        (at for i in range(max(1, len(words) - 3))
         if (at := body.find(" ".join(words[i : i + 4]))) >= 0), 0,
    )
    for number, offset in passage.metadata.get("page_breaks", []):
        if position >= offset:
            page = number
    return page


def _finish(draft: DraftQuestion, passage: Document) -> Question:
    options, answer = [o.strip() for o in draft.options], draft.answer.strip()
    if draft.type == "mcq":
        answer = next(o for o in options if o.lower() == answer.lower())
        random.shuffle(options)  # models favour some positions for the right answer
    elif draft.type == "true_false":
        options, answer = ["True", "False"], answer.capitalize()
    else:
        options = []
    meta = passage.metadata
    return Question(
        type=draft.type, question=draft.question.strip(), options=options, answer=answer,
        explanation=draft.explanation.strip(),
        source=Source(
            document=meta["source"], chapter=meta["chapter_title"], section=meta["section"],
            page=quote_page(draft.quote, passage), quote=draft.quote.strip(),
        ),
    )
