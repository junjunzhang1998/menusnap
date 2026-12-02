"""Hybrid retrieval over the 41-dish knowledge base.

Two channels, fused with Reciprocal Rank Fusion (RRF):
- dense: cosine similarity between a multilingual embedding of the menu dish and precomputed
  embeddings of every knowledge-base dish (data/kb_index.json, built by scripts/build_kb_index.py).
- keyword/alias: token overlap between the menu dish's names and every known name of each dish
  (English, Chinese, pinyin, other spellings). Chinese is compared in character bigrams.

Dense handles translations and descriptions ("spicy sesame noodles" -> dan dan noodles);
keyword handles exact names and short Chinese names that embeddings can confuse.
"""

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from menusnap.kb import KB, all_names

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INDEX_PATH = DATA_DIR / "kb_index.json"
RRF_K = 60
DENSE_DEPTH = 10  # only the top dense ranks vote in RRF
MIN_KEYWORD_SCORE = 0.34


def doc_text(entry: dict) -> str:
    """The text embedded for one knowledge-base dish."""
    names = " / ".join(all_names(entry)[:14])
    return f"{names}. {entry['cuisine']} {entry['course']}. {entry['description']}"


# --- keyword channel ---------------------------------------------------------------------------

_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def normalize(text: str) -> str:
    """Lowercase, drop accents (phở -> pho), '&' -> 'and', punctuation -> spaces."""
    text = unicodedata.normalize("NFKC", text).lower().replace("&", " and ").replace("'s", "s").replace("’s", "s")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    text = text.replace("đ", "d")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def tokens(text: str) -> set[str]:
    """Latin words (light singular form) plus Chinese/Japanese/Korean character bigrams."""
    text = normalize(text)
    out = set()
    for word in re.findall(r"[a-z0-9]+", text):
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        out.add(word)
    for run in re.findall(r"[぀-ヿ㐀-鿿가-힯]+", text):
        if len(run) == 1:
            out.add(run)
        out.update(run[i:i + 2] for i in range(len(run) - 1))
    return out - {"and", "with", "the", "of", "in"}


def alias_score(query: str, alias: str) -> float:
    q, a = normalize(query), normalize(alias)
    if not q or not a:
        return 0.0
    if q == a:
        return 1.0
    qt, at = tokens(q), tokens(a)
    if not qt or not at:
        return 0.0
    shared = len(qt & at)
    score = 0.7 * shared / len(at) + 0.3 * shared / len(qt)
    contained = (f" {a} " in f" {q} ") if not _CJK.search(a) else (a in q)
    if contained and len(a) >= 2:
        score = max(score, 0.9)
    return score


_EXACT: dict[str, str | None] = {}
for _id, _entry in KB.items():
    for _name in all_names(_entry):
        _key = normalize(_name)
        if _key in _EXACT and _EXACT[_key] != _id:
            _EXACT[_key] = None  # written the same way for two dishes: not an exact match
        else:
            _EXACT.setdefault(_key, _id)


def exact_alias_match(names: list[str]) -> str | None:
    """The dish id if a menu name is written exactly like one known name of one dish."""
    for name in names:
        kb_id = _EXACT.get(normalize(name))
        if kb_id:
            return kb_id
    return None


def keyword_ranking(names: list[str]) -> list[tuple[str, float]]:
    scores = []
    for kb_id, entry in KB.items():
        best = max((alias_score(n, a) for n in names if n for a in all_names(entry)), default=0.0)
        if best >= MIN_KEYWORD_SCORE:
            scores.append((kb_id, round(best, 4)))
    return sorted(scores, key=lambda x: -x[1])


# --- dense channel -----------------------------------------------------------------------------


def load_index(path: Path = INDEX_PATH) -> dict:
    index = json.loads(path.read_text(encoding="utf-8"))
    norms = [math.sqrt(sum(v * v for v in vec)) or 1.0 for vec in index["vectors"]]
    index["unit_vectors"] = [[v / n for v in vec] for vec, n in zip(index["vectors"], norms)]
    return index


_INDEX: dict | None = None


def get_index() -> dict:
    global _INDEX
    if _INDEX is None:
        _INDEX = load_index()
    return _INDEX


def dense_ranking(vector: list[float] | None) -> list[tuple[str, float]]:
    if vector is None:
        return []
    index = get_index()
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    q = [v / norm for v in vector]
    sims = [(doc["id"], sum(a * b for a, b in zip(q, unit))) for doc, unit in zip(index["docs"], index["unit_vectors"])]
    return [(kb_id, round(s, 4)) for kb_id, s in sorted(sims, key=lambda x: -x[1])]


# --- fusion ------------------------------------------------------------------------------------


@dataclass
class Candidate:
    kb_id: str
    rrf: float
    dense_rank: int | None = None
    dense_score: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class RetrievalResult:
    candidates: list[Candidate]
    dense_used: bool
    keyword_hits: int
    channels: dict = field(default_factory=dict)


def rrf_fuse(dense: list[tuple[str, float]], keyword: list[tuple[str, float]], top_k: int = 5,
             use_dense: bool = True, use_keyword: bool = True) -> list[Candidate]:
    cands: dict[str, Candidate] = {}
    if use_dense:
        for rank, (kb_id, score) in enumerate(dense[:DENSE_DEPTH], start=1):
            c = cands.setdefault(kb_id, Candidate(kb_id, 0.0))
            c.rrf += 1 / (RRF_K + rank)
            c.dense_rank, c.dense_score = rank, score
    if use_keyword:
        for rank, (kb_id, score) in enumerate(keyword, start=1):
            c = cands.setdefault(kb_id, Candidate(kb_id, 0.0))
            c.rrf += 1 / (RRF_K + rank)
            c.keyword_rank, c.keyword_score = rank, score
    ranked = sorted(cands.values(), key=lambda c: (-c.rrf, c.dense_rank or 99, c.keyword_rank or 99))
    for c in ranked:
        c.rrf = round(c.rrf, 5)
    return ranked[:top_k]


def query_text(name_original: str, name_en: str, description: str = "") -> str:
    """The text embedded for one menu dish."""
    parts = [p for p in [name_original, name_en if name_en != name_original else "", description] if p]
    return " | ".join(parts)


def retrieve(names: list[str], vector: list[float] | None, top_k: int = 5, mode: str = "hybrid") -> RetrievalResult:
    """Rank knowledge-base dishes for one menu dish. mode: hybrid, dense or keyword."""
    dense = dense_ranking(vector) if mode in ("hybrid", "dense") else []
    keyword = keyword_ranking(names) if mode in ("hybrid", "keyword") else []
    cands = rrf_fuse(dense, keyword, top_k, use_dense=mode != "keyword", use_keyword=mode != "dense")
    return RetrievalResult(cands, dense_used=bool(dense), keyword_hits=len(keyword))
