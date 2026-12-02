import pathlib

from fastapi import FastAPI
from pydantic import BaseModel

from .index import Index, answer

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

app = FastAPI(title="SpecRAG")
index = Index()


def load_data_dir(idx: Index, directory: pathlib.Path = DATA_DIR) -> int:
    total = 0
    for path in sorted(directory.glob("*.md")):
        total += idx.add_document(path.name, path.read_text(encoding="utf-8"))
    return total


load_data_dir(index)


class IngestRequest(BaseModel):
    source: str
    text: str


@app.get("/health")
def health():
    return {"chunks": len(index.chunks)}


@app.post("/ingest")
def ingest(req: IngestRequest):
    return {"added": index.add_document(req.source, req.text)}


@app.get("/ask")
def ask(q: str):
    return answer(index, q)
