"""Load PDF/DOCX/TXT files and split them into overlapping chunks."""
from pathlib import Path

from docx import Document
from pypdf import PdfReader


def read_file(name: str, stream) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(stream).pages)
    if suffix == ".docx":
        return "\n".join(p.text for p in Document(stream).paragraphs)
    return stream.read().decode("utf-8", errors="ignore")


def chunk_text(text: str, source: str, size: int = 120, overlap: int = 30) -> list[dict]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append({"source": source, "text": " ".join(words[start:start + size])})
        if start + size >= len(words):
            break
    return chunks
