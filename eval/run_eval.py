"""Top-1 retrieval check: does the first citation point at the expected source and section?
The query set is small and was written by the same person who wrote the sample documents, so the
score shows the pipeline works on this sample. It is not a general accuracy figure."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from specrag.app import DATA_DIR, load_data_dir  # noqa: E402
from specrag.index import Index, answer  # noqa: E402


def run() -> dict:
    idx = Index()
    load_data_dir(idx, DATA_DIR)
    queries = json.loads((ROOT / "eval" / "queries.json").read_text(encoding="utf-8"))
    hits = 0
    misses = []
    for item in queries:
        res = answer(idx, item["q"])
        top = res["citations"][0] if res["citations"] else None
        if top and top["source"] == item["source"] and top["section"] == item["section"]:
            hits += 1
        else:
            misses.append(item["q"])
    return {"queries": len(queries), "top1_hits": hits, "misses": misses}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
