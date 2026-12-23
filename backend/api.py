import logging
import threading
from contextlib import asynccontextmanager
from pathlib import PurePath

from fastapi import FastAPI, HTTPException, UploadFile

from backend import config
from backend.graph import QuizPipeline
from backend.ingest import IngestError
from backend.library import DocumentInfo, Library, default_embedder
from backend.llm import GeminiLLM, MissingKeyError
from backend.models import QuizRequest, QuizResponse
from backend.retrieval import default_reranker

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.library = Library.load()
    app.state.ingest_lock = threading.Lock()
    yield


app = FastAPI(title="QuizCraft API", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents": len(app.state.library.documents),
        "llm_configured": config.google_api_key() is not None,
    }


@app.get("/documents")
def documents() -> list[DocumentInfo]:
    return app.state.library.documents


# Plain `def` endpoints run in a worker thread, so slow work does not block the server.
@app.post("/ingest/upload")
def ingest_pdf(file: UploadFile) -> DocumentInfo:
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The file is larger than {config.MAX_UPLOAD_MB} MB.")
    name = PurePath((file.filename or "document.pdf").replace("\\", "/")).name
    with app.state.ingest_lock:
        try:
            library, info = app.state.library.add(data, name, default_embedder())
        except IngestError as exc:
            raise HTTPException(422, str(exc)) from exc
        if library is not app.state.library:
            library.save()
            app.state.library = library
    return info


@app.post("/quiz")
def generate_quiz(request: QuizRequest) -> QuizResponse:
    try:
        llm = GeminiLLM()
    except MissingKeyError as exc:
        raise HTTPException(503, str(exc)) from exc
    try:
        return QuizPipeline(
            app.state.library, default_embedder(), default_reranker(), llm
        ).run(request)
    except Exception as exc:
        log.exception("Quiz generation failed")
        raise HTTPException(502, "The language model request failed. See the server log.") from exc
