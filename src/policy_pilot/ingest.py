"""Load documents and split them into chunks that keep their section headings."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_MAX_CHARS = 900


@dataclass
class Chunk:
    id: str  # "<doc>:<n>", used as the citation key
    doc: str  # file stem
    title: str  # document title
    section: str  # heading path inside the document
    text: str

    @property
    def index_text(self) -> str:
        """What gets indexed: headings add useful words that the body may not repeat."""
        return f"{self.title} > {self.section}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    """Return (doc_id, markdown_text) for every .md, .txt and .pdf file."""
    docs = []
    for path in sorted(Path(docs_dir).iterdir()):
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            docs.append((path.stem, path.read_text(encoding="utf-8")))
        elif suffix == ".pdf":
            docs.append((path.stem, _pdf_to_markdown(path)))
    return docs


def _pdf_to_markdown(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [f"## Page {i}\n\n{(page.extract_text() or '').strip()}" for i, page in enumerate(reader.pages, 1)]
    return f"# {path.stem}\n\n" + "\n\n".join(pages)


def chunk_markdown(doc_id: str, text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Split by headings first, then pack paragraphs (tables stay whole where they fit)
    into chunks of up to max_chars. A short trailing paragraph is repeated at the start
    of the next chunk so an answer that spans the boundary is still retrievable."""
    title = doc_id
    sections: list[tuple[str, str]] = []
    path: list[str] = []
    body: list[str] = []

    def flush():
        content = "\n".join(body).strip()
        if content:
            sections.append((" > ".join(path[1:]) or title, content))
        body.clear()

    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            if level == 1:
                title, path = heading, [heading]
            else:
                path = (path or [title])[: level - 1] + [heading]
            continue
        body.append(line)
    flush()

    chunks: list[Chunk] = []
    for section, content in sections:
        pieces: list[str] = []
        for block in re.split(r"\n\s*\n", content):
            block = block.strip()
            if not block:
                continue
            pieces.extend([block] if len(block) <= max_chars else _split_long(block, max_chars))

        buf: list[str] = []
        for piece in pieces:
            if buf and len("\n\n".join(buf + [piece])) > max_chars:
                chunks.append(_make(doc_id, title, section, buf, len(chunks)))
                buf = [buf[-1]] if len(buf[-1]) <= max_chars // 3 else []
            buf.append(piece)
        if buf:
            chunks.append(_make(doc_id, title, section, buf, len(chunks)))
    return chunks


def _make(doc_id: str, title: str, section: str, parts: list[str], n: int) -> Chunk:
    return Chunk(id=f"{doc_id}:{n}", doc=doc_id, title=title, section=section, text="\n\n".join(parts))


def _split_long(block: str, max_chars: int) -> list[str]:
    lines = block.splitlines()
    if lines[0].lstrip().startswith("|") and len(lines) > 2:
        # Markdown table: split by rows and repeat the header in every piece.
        header, rows = lines[:2], lines[2:]
        out, cur = [], []
        for row in rows:
            if cur and len("\n".join(header + cur + [row])) > max_chars:
                out.append("\n".join(header + cur))
                cur = []
            cur.append(row)
        if cur:
            out.append("\n".join(header + cur))
        return out
    sentences = re.split(r"(?<=[.!?])\s+", block)
    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > max_chars:
            out.append(cur)
            cur = ""
        cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def chunk_corpus(docs_dir: Path, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc_id, text in load_documents(docs_dir):
        chunks.extend(chunk_markdown(doc_id, text, max_chars))
    return chunks
