"""A deterministic stand-in for the LLM, for tests and the offline eval. No network.

- match: re-runs retrieval for each dish and accepts the top candidate only if the keyword
  channel is very sure (score >= 0.8) or the dense channel is (cosine >= 0.78); else "none".
  This is a rule, not the real LLM matcher: the live eval measures the real one.
- generate/revise: picks option 1 and writes the deterministic summary (generate.fallback_output).
- critic_tool: calls verify_order with the recommended order. critic_verdict: approves.
- research / rough_estimate: canned answers for the dishes in CANNED_RECIPES / CANNED_ROUGH (the
  no-KB-match scenario); any other dish fails, so it stays unestimated as before.
"""

import json
from pathlib import Path

from menusnap.agents.researcher import ResearchedIngredient, ResearchedRecipe
from menusnap.fallback import RoughEstimate, RoughEstimates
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


# Recipes made of snapshot ingredients are researched. Any other dish fails research; the ones in
# CANNED_ROUGH (jellyfish, lamb: not in the snapshots) then get the rough estimate instead.
CANNED_RECIPES = {
    "moo goo gai pan": ResearchedRecipe(
        english_name="Moo Goo Gai Pan", portion_category="plated_entree",
        ingredients=[ResearchedIngredient(name=n, grams=g) for n, g in [
            ("chicken breast", 150), ("mushroom", 80), ("snow peas", 50), ("water chestnuts", 30),
            ("bamboo shoots", 30), ("carrot", 20), ("garlic", 6), ("chicken broth", 40), ("soy sauce", 10),
            ("cornstarch", 8), ("cooking oil", 12), ("water", 20)]],
        source_urls=["https://example.org/moo-goo-gai-pan"], notes="Some versions add bok choy."),
    "shrimp with lobster sauce": ResearchedRecipe(
        english_name="Shrimp with Lobster Sauce", portion_category="plated_entree",
        ingredients=[ResearchedIngredient(name=n, grams=g) for n, g in [
            ("shrimp", 150), ("ground pork", 40), ("egg", 40), ("chicken broth", 120), ("garlic", 6), ("scallion", 10),
            ("cornstarch", 10), ("soy sauce", 8), ("cooking oil", 14)]],
        source_urls=["https://example.org/shrimp-lobster-sauce"], notes="There is no lobster in it."),
    "peking duck": ResearchedRecipe(
        english_name="Peking Duck", portion_category="plated_entree",
        ingredients=[ResearchedIngredient(name=n, grams=g) for n, g in [
            ("roast duck", 220), ("wheat flour", 40), ("scallion", 15), ("cucumber", 20), ("hoisin sauce", 20)]],
        source_urls=["https://example.org/peking-duck"]),
}
CANNED_ROUGH = {
    "Cold Jellyfish Salad": dict(english_name="Cold Jellyfish Salad", portion_category="vegetable_plate", kcal_low=90,
                                 kcal_typical=150, kcal_high=230, protein_low_g=5, protein_typical_g=9, protein_high_g=13,
                                 grams_typical=180, contains=["soy", "sesame", "gluten"]),
    "Cumin Lamb": dict(english_name="Cumin Lamb", portion_category="plated_entree", kcal_low=480, kcal_typical=620,
                       kcal_high=780, protein_low_g=30, protein_typical_g=38, protein_high_g=46, grams_typical=300,
                       contains=["other_meat"]),
}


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
        if stage == "research":
            dish = messages[-1]["content"].removeprefix("Dish: ").split(" (")[0].split(".")[0].strip().lower()
            if dish in CANNED_RECIPES:
                return CANNED_RECIPES[dish]
            raise ValueError(f"no canned recipe for {dish}")
        if stage == "rough_estimate":
            payload = json.loads(messages[-1]["content"])
            return RoughEstimates(estimates=[RoughEstimate(dish_id=p["dish_id"], **CANNED_ROUGH[p["english_name"]])
                                             for p in payload if p["english_name"] in CANNED_ROUGH])
        raise ValueError(f"unexpected stage {stage}")

    return FakeLLM(handler)
