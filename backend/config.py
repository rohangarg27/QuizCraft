"""All tunables in one place; each can be overridden by an environment variable."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", ROOT / "storage"))

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-flash-lite-latest")

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
# Optional local directories, for machines that cannot download from Hugging Face.
EMBED_MODEL_PATH = os.getenv("EMBED_MODEL_PATH") or None
RERANK_MODEL_PATH = os.getenv("RERANK_MODEL_PATH") or None

# Children are what we search; parents are what the LLM reads.
# all-MiniLM truncates at 256 tokens, so children must stay well below that.
CHILD_CHARS = 500
CHILD_OVERLAP = 80
PARENT_CHARS = 1600

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_QUESTIONS = 15


def google_api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or None
