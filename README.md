# QuizCraft

Turns a textbook PDF into a quiz. Every question cites the page it came from, and its answer is
checked before you see it. The NCERT Class 9 Science book is already indexed.

## Run it

You need Python 3.12 or newer and a [free Gemini API key](https://aistudio.google.com/apikey).

```bash
pip install -r requirements.txt
cp example.env .env   # then put your key in .env
streamlit run frontend/app.py
```

The first run downloads two small search models (about 170 MB).

## How it works

```
topic ─► route ─► expand query ─► hybrid search ─► rerank ─► grade ─► write quiz ─► verify ─► quiz
           │            ▲                                      │          ▲            │
           │            └────────── nothing relevant ──────────┘          └─ too few ──┘
           └─ "chapter 9" ─► sample the whole chapter ─► write quiz
```

| Step | What it does | Code |
|---|---|---|
| Ingest | Reads two-column pages in the right order; tags chapter, section and page | `backend/ingest.py` |
| Parent and child chunks | Searches small chunks with contextual headers; gives the LLM the full passage | `backend/ingest.py` |
| Hybrid search | BM25 and embeddings, merged with LangChain's `EnsembleRetriever` | `backend/retrieval.py` |
| Rerank | A cross-encoder reorders the best candidates | `backend/retrieval.py` |
| Corrective RAG | Drops irrelevant passages, rewrites the search once, then declines instead of inventing | `backend/graph.py` |
| Verify | Checks each quote against the page, then a second model call solves the question without seeing the key. Mismatches are thrown away and rewritten | `backend/graph.py` |

The flow is a LangGraph state machine. Search runs locally; only the writing and checking steps use
Gemini, about four calls per quiz. If the main model is overloaded, a lighter one takes over.

## Retrieval benchmark

38 student-style questions about the science book (`eval/golden.json`). A hit means the passage with
the answer was returned.

| Set-up | Right passage first | In top 3 | In top 6 |
|---|---|---|---|
| Original: 500-word chunks, embeddings only | 55% | 68% | 79% |
| New chunks, embeddings only | 79% | 89% | 97% |
| New chunks, hybrid | 82% | 89% | 100% |
| **New chunks, hybrid and reranker** | **82%** | **97%** | **100%** |

The new top 3 is also half as long: about 710 words, down from 1,490. The questions were written
while building this, so treat the scores as a guide and not as an independent test.

Run it yourself, with no API key: `python -m eval.retrieval_eval`

## Deploy

**Streamlit Community Cloud (free).** At [share.streamlit.io](https://share.streamlit.io), create an app
from this repository with the main file `frontend/app.py`. In Advanced settings, choose Python 3.12 and
add this secret:

```toml
GOOGLE_API_KEY = "your-key"
```

Leave the secret out to have each visitor enter their own key. If you add it, visitors use your quota.

**Docker, for any container host:**

```bash
docker build -t quizcraft .
docker run -p 8501:8501 -e GOOGLE_API_KEY=your-key quizcraft
```

## REST API

```bash
uvicorn backend.api:app --port 8000
```

`POST /quiz`, `POST /ingest/upload`, `GET /documents` and `GET /health`. Interactive docs are at `/docs`.
The API has no login, and uploads are shared by all callers, so do not expose it publicly as it is.

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest
python -m backend.build_index data/sci_9.pdf   # after changing how PDFs are chunked
```

Scanned PDFs need OCR first. Questions about diagrams are not supported.
