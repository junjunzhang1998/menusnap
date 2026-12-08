"""Step 2 (Estimate): match each menu dish to a knowledge-base dish and attach its nutrition.

Order of matching, cheapest and most certain first:
1. Project 1 recipe: a menu name is a Project 1 dish alias (p1.DISH_ALIASES), e.g. "麻婆豆腐".
2. Exact alias: a menu name is written exactly like a known name of one knowledge-base dish.
3. Hybrid retrieval (dense + keyword, RRF) gives the top candidates, and one batched LLM call
   picks the best candidate for each remaining dish, or "none".
A dish with no match gets no numbers and is never recommended; the result says why.
"""

import json

from menusnap import p1
from menusnap.kb import KB, full_serving_nutrition
from menusnap.llm import LLMError, Trace, structured
from menusnap.retrieval import exact_alias_match, query_text, retrieve
from menusnap.schemas import Dish, MatchDecisions

P1_TO_KB = {entry["p1_recipe"]: kb_id for kb_id, entry in KB.items() if "p1_recipe" in entry}

MATCHER_PROMPT = """You match dishes from a restaurant menu to a nutrition knowledge base.
For each menu dish you get up to 5 candidate knowledge-base dishes. Pick the candidate that is
the same dish (same main ingredients and cooking method; small variations like spice level or
an extra garnish are fine). If none of the candidates is the same dish, answer "none". Never
pick a dish because it shares one ingredient or a cuisine. If the menu dish is a variant of the
candidate (e.g. vegetarian version, with rice, different protein), still pick it only if the
nutrition would be similar, and say how it differs in `caveat`.
Return one decision per menu dish, using the exact ids given."""


def p1_match(names: list[str]) -> str | None:
    for name in names:
        key = " ".join(name.lower().split())
        if key in p1.DISH_ALIASES:
            return P1_TO_KB[p1.DISH_ALIASES[key]]
    return None


def _estimate_for(kb_id: str, portion_profile: str = "regular") -> dict:
    entry = KB[kb_id]
    numbers = full_serving_nutrition(kb_id, portion_profile)
    return {
        "kb_id": kb_id,
        "kb_name": entry["name_en"],
        "kb_name_zh": entry["name_zh"],
        "course": entry["course"],
        "cuisine": entry["cuisine"],
        "tags": entry["tags"],
        "contains": entry["contains"],
        "vegetarian": entry["vegetarian"],
        "full_serving": numbers,
        "confidence": "high",
        "sources": [],
    }


def match_and_estimate(dishes: list[Dish], llm, embedder, trace: Trace, retrieval_mode: str = "hybrid",
                       portion_profile: str = "regular") -> dict[str, dict]:
    """Return {dish_id: record}. record["estimate"] is None when the dish could not be matched.

    portion_profile sets the assumed full-order weight (see data/portion_profiles.json)."""
    records: dict[str, dict] = {}
    pending: list[Dish] = []
    for dish in dishes:
        names = [dish.name_original, dish.name_en]
        kb_id = p1_match(names)
        method = "p1_recipe_alias"
        if kb_id is None:
            kb_id = exact_alias_match(names)
            method = "kb_exact_alias"
        if kb_id:
            records[dish.id] = {"method": method, "candidates": [], "caveat": "", "estimate": _estimate_for(kb_id, portion_profile)}
        else:
            pending.append(dish)

    if not pending:
        return records

    # Dense channel: one embedding call for every unmatched dish. If it fails, keyword only.
    texts = [query_text(d.name_original, d.name_en, d.description) for d in pending]
    try:
        vectors = embedder.embed(texts, trace) if embedder is not None else [None] * len(pending)
        dense_error = None
    except Exception as e:  # the app keeps working without embeddings
        vectors, dense_error = [None] * len(pending), f"{type(e).__name__}"

    retrieved = {}
    for dish, vector in zip(pending, vectors):
        result = retrieve([dish.name_original, dish.name_en], vector, mode=retrieval_mode)
        retrieved[dish.id] = result
        records[dish.id] = {
            "method": "hybrid_rag",
            "dense_used": result.dense_used,
            "dense_error": dense_error,
            "candidates": [c.as_dict() for c in result.candidates],
            "caveat": "",
            "estimate": None,
            "reason": "no knowledge-base candidates" if not result.candidates else "",
        }

    to_ask = [d for d in pending if retrieved[d.id].candidates]
    if not to_ask:
        return records

    payload = []
    for dish in to_ask:
        payload.append({
            "dish_id": dish.id,
            "menu_name": dish.name_original,
            "english_name": dish.name_en,
            "menu_description": dish.description,
            "candidates": [
                {"kb_id": c.kb_id, "name": KB[c.kb_id]["name_en"], "chinese": KB[c.kb_id]["name_zh"],
                 "description": KB[c.kb_id]["description"]}
                for c in retrieved[dish.id].candidates
            ],
        })
    messages = [
        {"role": "system", "content": MATCHER_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        decisions = structured(llm, trace, "match", messages, MatchDecisions)
        by_dish = {m.dish_id: m for m in decisions.matches}
    except LLMError as e:
        by_dish = {}
        for dish in to_ask:
            records[dish.id]["reason"] = f"matcher failed: {e}"

    for dish in to_ask:
        decision = by_dish.get(dish.id)
        rec = records[dish.id]
        allowed = {c.kb_id for c in retrieved[dish.id].candidates}
        if decision is None:
            rec["reason"] = rec["reason"] or "matcher gave no decision"
        elif decision.kb_id == "none":
            rec["reason"] = "matcher: no candidate is the same dish"
        elif decision.kb_id not in allowed:
            rec["reason"] = f"matcher picked '{decision.kb_id}', which was not a candidate; treated as no match"
        else:
            rec["estimate"] = _estimate_for(decision.kb_id, portion_profile)
            rec["caveat"] = decision.caveat
    return records
