"""Matching order: Project 1 recipe, exact alias, then hybrid RAG + LLM matcher."""

from conftest import dishes_from
from menusnap.estimate import match_and_estimate
from menusnap.llm import FakeLLM, Trace
from menusnap.schemas import MatchDecision, MatchDecisions


def matcher(kb_id_for):
    """A fake LLM whose matcher answers kb_id_for(dish_payload)."""
    import json

    def handler(stage, messages, rf, tools):
        assert stage == "match"
        payload = json.loads(messages[-1]["content"])
        return MatchDecisions(matches=[MatchDecision(dish_id=p["dish_id"], kb_id=kb_id_for(p)) for p in payload])
    return FakeLLM(handler)


def test_project_1_recipe_is_matched_first_without_llm(embedder):
    llm = matcher(lambda p: "none")
    recs = match_and_estimate(dishes_from([("麻婆豆腐", None), ("Fried Rice", 9.0)]), llm, embedder, Trace())
    assert recs["d1"]["method"] == "p1_recipe_alias" and recs["d1"]["estimate"]["kb_id"] == "mapo_tofu"
    assert recs["d2"]["estimate"]["kb_id"] == "egg_fried_rice"
    assert llm.log == []  # no LLM call needed


def test_exact_alias_skips_llm(embedder):
    llm = matcher(lambda p: "none")
    recs = match_and_estimate(dishes_from([("宮保雞丁", "Kung Pao Chicken", 12.0)]), llm, embedder, Trace())
    assert recs["d1"]["method"] == "kb_exact_alias"
    assert recs["d1"]["estimate"]["kb_id"] == "kung_pao_chicken"


def test_rag_candidates_go_to_one_batched_matcher_call(embedder):
    llm = matcher(lambda p: p["candidates"][0]["kb_id"])
    dishes = dishes_from([("成都担担面", "Chengdu Dan Dan Noodles", 12.0), ("Crispy Pork Egg Rolls", 6.0)])
    recs = match_and_estimate(dishes, llm, embedder, Trace())
    assert len(llm.log) == 1
    assert recs["d1"]["method"] == "hybrid_rag" and recs["d1"]["estimate"]["kb_id"] == "dan_dan_noodles"
    assert recs["d2"]["estimate"]["kb_id"] == "spring_rolls"
    assert recs["d1"]["candidates"] and recs["d1"]["dense_used"]


def test_matcher_none_means_no_estimate(embedder):
    recs = match_and_estimate(dishes_from([("北京烤鸭", "Peking Duck", 40.0)]), matcher(lambda p: "none"), embedder, Trace())
    assert recs["d1"]["estimate"] is None
    assert "no candidate" in recs["d1"]["reason"]


def test_matcher_cannot_pick_a_non_candidate(embedder):
    dishes = dishes_from([("北京烤鸭", "Peking Duck", 40.0)])
    recs = match_and_estimate(dishes, matcher(lambda p: "not_a_real_id"), embedder, Trace())
    assert recs["d1"]["estimate"] is None
    assert "not a candidate" in recs["d1"]["reason"]


def test_embedding_failure_falls_back_to_keyword_channel():
    class Broken:
        def embed(self, texts, trace=None):
            raise RuntimeError("vertex down")

    llm = matcher(lambda p: p["candidates"][0]["kb_id"])
    recs = match_and_estimate(dishes_from([("Chengdu Dan Dan Noodles", 12.0)]), llm, Broken(), Trace())
    assert recs["d1"]["dense_error"] == "RuntimeError"
    assert recs["d1"]["estimate"]["kb_id"] == "dan_dan_noodles"
