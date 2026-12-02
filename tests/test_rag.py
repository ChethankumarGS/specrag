import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from eval.run_eval import run  # noqa: E402
from specrag.app import app  # noqa: E402
from specrag.chunker import chunk_markdown  # noqa: E402
from specrag.index import Index, answer  # noqa: E402


def test_chunker_splits_on_headings():
    chunks = chunk_markdown("a.md", "# One\n\nfirst text\n\n## Two Words\n\nsecond text")
    assert [c.section for c in chunks] == ["one", "two-words"]
    assert chunks[1].cite == "a.md#two-words"


def test_search_ranks_relevant_chunk_first():
    idx = Index()
    idx.add_document("a.md", "# Cats\n\nCats purr and sleep all day.\n\n# Pumps\n\nThe pump runs at 40 psi pressure.")
    top = idx.search("pump pressure", k=1)[0][1]
    assert top.section == "pumps"


def test_answer_has_citation_and_text():
    idx = Index()
    idx.add_document("a.md", "# Pumps\n\nThe pump runs at 40 psi. Service it yearly.")
    res = answer(idx, "what psi does the pump run at")
    assert res["found"]
    assert "40 psi" in res["answer"]
    assert res["citations"][0]["source"] == "a.md"


def test_unknown_question_is_not_answered():
    idx = Index()
    idx.add_document("a.md", "# Pumps\n\nThe pump runs at 40 psi.")
    assert answer(idx, "chocolate cake recipe")["found"] is False


def test_eval_on_sample_data():
    result = run()
    assert result["queries"] >= 9
    assert result["top1_hits"] >= result["queries"] - 1, result["misses"]


def test_api_ask_and_ingest():
    client = TestClient(app)
    assert client.get("/health").json()["chunks"] > 0
    r = client.get("/ask", params={"q": "What is the supply voltage of the PT-200?"}).json()
    assert r["found"] and r["citations"][0]["section"] == "specifications"
    added = client.post("/ingest", json={"source": "new.md", "text": "# Valve\n\nThe valve opens at 3 bar."}).json()
    assert added["added"] == 1
