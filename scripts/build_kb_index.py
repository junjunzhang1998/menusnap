"""Embed the knowledge base (and the offline eval's queries) with the multilingual Vertex model.

Writes:
- data/kb_index.json: one vector per knowledge-base dish. Committed; the app loads it at startup
  and only embeds the menu dishes at request time.
- eval/query_vectors.json: vectors for every eval query and scenario dish, so the offline eval
  and tests can run the dense channel with real vectors and no network.

Re-run after editing data/kb_dishes.json, eval/retrieval_queries.json or eval/scenarios.json:
    uv run python scripts/build_kb_index.py
"""

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from menusnap.kb import KB  # noqa: E402
from menusnap.llm import EMBEDDING_MODEL, VertexEmbedder  # noqa: E402
from menusnap.retrieval import doc_text, query_text  # noqa: E402

BATCH = 16


def embed_all(embedder: VertexEmbedder, texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), BATCH):
        out += embedder.embed(texts[i:i + BATCH])
        print(f"  embedded {min(i + BATCH, len(texts))}/{len(texts)}")
    return [[round(v, 5) for v in vec] for vec in out]


def eval_query_texts() -> list[str]:
    texts = []
    queries = json.loads((ROOT / "eval" / "retrieval_queries.json").read_text(encoding="utf-8"))["queries"]
    texts += [query_text(q["name_original"], q["name_en"]) for q in queries]
    scenarios = json.loads((ROOT / "eval" / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    for s in scenarios:
        texts += [query_text(m["name_original"], m["name_en"], m.get("description", "")) for m in s["menu"]]
    return list(dict.fromkeys(texts))


def main() -> None:
    embedder = VertexEmbedder()
    docs = [{"id": kb_id, "text": doc_text(entry)} for kb_id, entry in KB.items()]
    print(f"Knowledge base: {len(docs)} dishes")
    vectors = embed_all(embedder, [d["text"] for d in docs])
    index = {
        "_about": f"Embeddings of data/kb_dishes.json by {EMBEDDING_MODEL}, built {date.today().isoformat()} "
                  "by scripts/build_kb_index.py. docs[i] goes with vectors[i].",
        "model": EMBEDDING_MODEL,
        "dim": len(vectors[0]),
        "docs": docs,
        "vectors": vectors,
    }
    (ROOT / "data" / "kb_index.json").write_text(json.dumps(index, ensure_ascii=False) + "\n", encoding="utf-8")

    texts = eval_query_texts()
    print(f"Eval queries: {len(texts)} texts")
    qvecs = embed_all(embedder, texts)
    out = {"_about": f"Query vectors by {EMBEDDING_MODEL} for the offline eval, built {date.today().isoformat()}.",
           "model": EMBEDDING_MODEL, "vectors": dict(zip(texts, qvecs))}
    (ROOT / "eval" / "query_vectors.json").write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote data/kb_index.json and eval/query_vectors.json")


if __name__ == "__main__":
    try:  # Windows consoles default to cp1252, which cannot print Chinese dish names
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):  # not a reconfigurable text stream: keep it as is
        pass
    main()
