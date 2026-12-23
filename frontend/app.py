"""QuizCraft web app. Runs the pipeline in process, so this one command is the whole app:

    streamlit run frontend/app.py
"""
import logging
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Hosted Streamlit keeps secrets in st.secrets; the backend reads the environment.
try:
    for name in ("GOOGLE_API_KEY", "GEMINI_MODEL"):
        if name in st.secrets:
            os.environ.setdefault(name, str(st.secrets[name]))
except FileNotFoundError:
    pass

from backend import config  # noqa: E402
from backend.graph import QuizPipeline, same_answer  # noqa: E402
from backend.ingest import IngestError  # noqa: E402
from backend.library import Library, default_embedder  # noqa: E402
from backend.llm import GeminiLLM  # noqa: E402
from backend.models import QuizRequest  # noqa: E402
from backend.retrieval import default_reranker  # noqa: E402

TYPES = {"mcq": "Multiple choice", "true_false": "True or false", "fill_blank": "Fill in the blank"}

st.set_page_config(page_title="QuizCraft", page_icon="📘")


@st.cache_resource(show_spinner="Loading the search models…")
def load_models():
    return default_embedder(), default_reranker()


@st.cache_resource(show_spinner="Opening the library…")
def shared_library() -> Library:
    return Library.load()


# Each visitor gets their own library, so uploads are never visible to other people.
state = st.session_state
if "library" not in state:
    state.library = shared_library()

st.title("QuizCraft")
st.write("Quizzes written from your textbook. Every answer is checked and shows its source page.")

with st.sidebar:
    st.header("Library")
    if not state.library.documents:
        st.info("Add a PDF to begin.")
    names = {d.doc_id: d.name for d in state.library.documents}
    selected = st.multiselect(
        "Use these documents", list(names), default=list(names), format_func=names.get
    )
    upload = st.file_uploader("Add a PDF", type=["pdf"], max_upload_size=config.MAX_UPLOAD_MB)
    if upload and st.button("Add to library"):
        try:
            with st.spinner("Reading and indexing the PDF…"):
                state.library, info = state.library.add(
                    upload.getvalue(), upload.name, load_models()[0]
                )
        except IngestError as exc:
            st.error(str(exc))
        else:
            st.rerun()

    api_key = config.google_api_key()
    if not api_key:
        api_key = st.text_input(
            "Gemini API key", type="password",
            help="Free at aistudio.google.com/apikey. Kept only for this browser session.",
        )

chapters = {
    f"Chapter {n}: {title}": (d.doc_id, n)
    for d in state.library.documents if d.doc_id in selected
    for n, title in d.chapters.items()
}
with st.form("request"):
    topic = st.text_input("Topic", placeholder="Why objects float, or Chapter 9")
    chapter = st.selectbox(
        "Or a whole chapter", list(chapters), index=None, placeholder="Choose a chapter"
    )
    left, right = st.columns(2)
    count = left.slider("Questions", 1, config.MAX_QUESTIONS, 5)
    difficulty = right.select_slider("Difficulty", ["easy", "medium", "hard"], value="medium")
    types = st.multiselect("Question types", list(TYPES), default=["mcq"], format_func=TYPES.get)
    submitted = st.form_submit_button("Create quiz", type="primary")

if submitted:
    state.pop("quiz", None)
    if not api_key:
        st.error("Enter a Gemini API key in the sidebar first.")
    elif not selected:
        st.error("Choose at least one document in the sidebar.")
    elif not types:
        st.error("Choose at least one question type.")
    elif not chapter and len(topic.strip()) < 2:
        st.error("Enter a topic or choose a chapter.")
    else:
        doc_ids = selected
        if chapter:
            doc_id, number = chapters[chapter]
            doc_ids, topic = [doc_id], f"Chapter {number} {topic}".strip()
        request = QuizRequest(
            topic=topic[:300], num_questions=count, difficulty=difficulty,
            question_types=types, doc_ids=doc_ids,
        )
        try:
            with st.spinner("Finding passages, writing questions and checking the answers…"):
                pipeline = QuizPipeline(state.library, *load_models(), GeminiLLM(api_key))
                state.quiz = pipeline.run(request)
                state.quiz_id = state.get("quiz_id", 0) + 1
                state.marked = False
        except Exception as exc:
            logging.getLogger(__name__).exception("Quiz generation failed")
            text = str(exc).lower()
            if "api key" in text or "api_key" in text or "permission" in text:
                st.error("Gemini rejected the API key. Check it and try again.")
            elif "429" in text or "quota" in text or "exhausted" in text:
                st.error("The Gemini free quota is used up for now. Wait a minute and try again.")
            elif "503" in text or "unavailable" in text or "timed out" in text:
                st.error("Gemini is overloaded right now. Try again in a minute.")
            else:
                st.error("The quiz could not be created. Try again in a moment.")

if quiz := state.get("quiz"):
    if quiz.message:
        st.info(quiz.message)
    if quiz.questions:
        with st.form(f"quiz-{state.quiz_id}"):
            replies = []
            for i, q in enumerate(quiz.questions, start=1):
                key = f"reply-{state.quiz_id}-{i}"
                st.markdown(f"**{i}. {q.question}**")
                if q.options:
                    replies.append(st.radio(
                        "Answer", q.options, index=None, key=key, label_visibility="collapsed"
                    ))
                else:
                    replies.append(st.text_input("Your answer", key=key))
            if st.form_submit_button("Check answers", type="primary"):
                state.marked = True

        if state.marked:
            right_answers = [
                reply == q.answer if q.options else same_answer(reply or "", q.answer)
                for q, reply in zip(quiz.questions, replies)
            ]
            st.subheader(f"You got {sum(right_answers)} of {len(right_answers)}")
            for i, (q, reply, ok) in enumerate(
                zip(quiz.questions, replies, right_answers), start=1
            ):
                with st.expander(f"{'✅' if ok else '❌'} {i}. {q.question}", expanded=not ok):
                    st.markdown(f"**Answer:** {q.answer}")
                    if not ok:
                        st.markdown(f"**You said:** {reply or 'nothing'}")
                    st.write(q.explanation)
                    where = " · ".join(filter(
                        None, [q.source.document, q.source.section, f"page {q.source.page}"]
                    ))
                    st.caption(f"“{q.source.quote}” ({where})")
    with st.expander("How this quiz was made"):
        for step in quiz.trace:
            st.text(step)
