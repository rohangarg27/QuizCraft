FROM python:3.12-slim

RUN useradd --create-home app
WORKDIR /app
ENV PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/app/models

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app . .
RUN chown app /app
USER app

# Bake the search models in, so the first visitor does not wait for a download.
RUN python -c "from backend.library import default_embedder as e; from backend.retrieval import default_reranker as r; e(); assert r()"

EXPOSE 8501
# The web app contains the whole pipeline. For the REST API instead, run:
#   uvicorn backend.api:app --host 0.0.0.0 --port 8000
CMD ["sh", "-c", "streamlit run frontend/app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true"]
