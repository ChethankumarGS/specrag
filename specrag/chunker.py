import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    source: str
    section: str
    text: str

    @property
    def cite(self) -> str:
        return f"{self.source}#{self.section}"


def chunk_markdown(source: str, text: str, max_words: int = 90) -> list:
    """Split markdown into chunks. A heading starts a new section. Long sections are split on paragraphs."""
    chunks = []
    section = "intro"
    buf = []

    def flush():
        nonlocal buf
        body = " ".join(buf).strip()
        if body:
            chunks.append(Chunk(source, section, body))
        buf = []

    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        m = re.match(r"^#{1,6}\s+(.*)$", para.splitlines()[0])
        if m:
            flush()
            section = re.sub(r"[^a-z0-9]+", "-", m.group(1).lower()).strip("-") or "section"
            para = "\n".join(para.splitlines()[1:]).strip()
            if not para:
                continue
        words = sum(len(p.split()) for p in buf) + len(para.split())
        if buf and words > max_words:
            flush()
        buf.append(para.replace("\n", " "))
    flush()
    return chunks
