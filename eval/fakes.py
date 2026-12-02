"""A deterministic stand-in for the LLM, for tests and the offline eval. No network.

- match: re-runs retrieval for each dish and accepts the top candidate only if the keyword
  channel is very sure (score >= 0.8) or the dense channel is (cosine >= 0.78); else "none".
  This is a rule, not the real LLM matcher: the live eval measures the real one.
- generate/revise: picks option 1 and writes the deterministic summary (generate.fallback_output).
- critic_tool: calls verify_order with the recommended order. critic_verdict: approves.
"""

import json
from pathlib import Path

from menusnap.generate import fallback_output
from menusnap.llm import CachedEmbedder, FakeLLM, ToolCall
from menusnap.retrieval import query_text, retrieve
from menusnap.schemas import CriticVerdict, Goals, MatchDecision, MatchDecisions

QUERY_VECTORS = Path(__file__).resolve().parent / "query_vectors.json"
KEYWORD_SURE = 0.8
DENSE_SURE = 0.78


def cached_embedder() -> CachedEmbedder:
    return CachedEmbedder(json.loads(QUERY_VECTORS.read_text(encoding="utf-8"))["vectors"])


def rule_match(dish: dict, embedder) -> str:
    vector = embedder.embed([query_text(dish["menu_name"], dish["english_name"], dish.get("menu_description", ""))])[0]
    result = retrieve([dish["menu_name"], dish["english_name"]], vector)
    if not result.candidates:
        return "none"
    top = result.candidates[0]
    if (top.keyword_score or 0) >= KEYWORD_SURE or (top.dense_score or 0) >= DENSE_SURE:
        return top.kb_id
    return "none"


def make_fake_llm(embedder=None) -> FakeLLM:
    embedder = embedder or cached_embedder()

    def handler(stage, messages, response_format, tools):
        if stage == "match":
            payload = json.loads(messages[-1]["content"])
            return MatchDecisions(matches=[MatchDecision(dish_id=d["dish_id"], kb_id=rule_match(d, embedder)) for d in payload])
        if stage in ("generate", "revise"):
            payload = json.loads(messages[1]["content"])
            if "options" not in payload:
                raise NotImplementedError("The offline fake does not play mode A (generator only).")
            return fallback_output(payload["options"][0], payload["status"], Goals(**payload["goals"]))
        if stage == "critic_tool":
            review = json.loads(messages[1]["content"])
            order = review["recommendation"]["order"]
            return [ToolCall(id="call_1", name="verify_order", arguments={"order": order})]
        if stage == "critic_verdict":
            return CriticVerdict(approve=True)
        raise ValueError(f"unexpected stage {stage}")

    return FakeLLM(handler)
