"""Rebuild the bundled library: python -m backend.build_index data/sci_9.pdf [more.pdf ...]"""
import sys
from pathlib import Path

from backend.library import Library, default_embedder

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    library = Library()
    for path in map(Path, sys.argv[1:]):
        library, info = library.add(path.read_bytes(), path.name, default_embedder())
        print(f"{info.name}: {info.pages} pages, {len(info.chapters)} chapters, {info.chunks} chunks")
    library.save()
