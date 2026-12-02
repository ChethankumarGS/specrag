# SpecRAG

Retrieval and cited answers over engineering datasheets and SOPs, as a small FastAPI service.

## What it does

* Splits markdown documents into chunks by heading (`specrag/chunker.py`). Every chunk keeps its source file and
  section, which become the citation.
* Indexes chunks with TF-IDF vectors and ranks them by cosine similarity (`specrag/index.py`).
* Answers by returning the best matching sentences from the top chunk, with citations for the top three hits.
  If nothing scores above a threshold it says nothing was found instead of guessing.
* HTTP API: `GET /ask?q=...`, `POST /ingest` (`{"source", "text"}`), `GET /health`.
* An evaluation script (`eval/run_eval.py`) checks that the first citation for each of 9 sample questions points
  at the expected source and section. It currently gets 8 of 9: the question about how often the PT-200 is
  calibrated retrieves the specifications section instead of calibration.

## Run it

```
pip install -r requirements.txt
uvicorn specrag.app:app --reload
curl 'localhost:8000/ask?q=How%20often%20should%20the%20PT-200%20be%20calibrated%3F'
python -m pytest -q
python eval/run_eval.py
```

## Limits

* **No LLM and no neural embeddings.** Retrieval is TF-IDF and answers are extracted sentences. Swapping in an
  embedding model or an LLM API would be a change to `index.py` and `answer()`.
* The two documents in `data/` are synthetic samples written for this repo. No real manuals, calibration tables
  or SOPs are included.
* The evaluation set is 9 questions written by the author against those 2 documents. It shows the pipeline
  works. It is not an accuracy measurement and says nothing about real documents.
* Only markdown input. No PDF parsing yet.
