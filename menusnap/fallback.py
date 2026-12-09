"""Estimates for dishes with no knowledge-base match: researcher first, then a rough LLM estimate.

Order per dish: knowledge-base hit (menusnap/estimate.py) -> recipe researcher (Google Search
grounding, Python does the math, confidence "medium") -> plain LLM estimate (confidence "low").
Each step has an 8 s timeout; any error drops to the next step without a user-facing warning (the
reason is kept in the record's `fallback_trail` for the technical view). A dish that fails every
step keeps `estimate: None` and is left out, as before.

Researcher calls run in parallel (one per dish); the rough estimate is one batched call, retried
once on a temporary provider error (5xx, rate limit) if at least MIN_RETRY_SECONDS of its 8 s are left.
The trail keeps each step's real error text. The researcher's first call in a process gets 15 s
(see researcher.current_timeout).
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pydantic import BaseModel, Field

from menusnap.agents import researcher
from menusnap.kb import ASSUMPTION_LABEL, MEAT_FLAGS, PORTION_CATEGORIES, PORTION_PROFILES
from menusnap.llm import Trace, is_transient, structured
from menusnap.schemas import Dish

ROUGH_TIMEOUT_SECONDS = 8.0
MIN_RETRY_SECONDS = 1.0  # a retry needs at least this much of the 8 s left
TRAIL_TEXT_CHARS = 200
MAX_KCAL_PER_ORDER = 3000
MAX_PROTEIN_PER_ORDER = 200


class RoughEstimate(BaseModel):
    dish_id: str
    english_name: str
    portion_category: researcher.CategoryName
    kcal_low: float
    kcal_typical: float
    kcal_high: float
    protein_low_g: float
    protein_typical_g: float
    protein_high_g: float
    grams_typical: float = Field(description="Weight of one full restaurant order in grams.")
    contains: list[researcher.Flag] = Field(default_factory=list)
    tags: list[researcher.AvoidTag] = Field(default_factory=list)


class RoughEstimates(BaseModel):
    estimates: list[RoughEstimate]


ROUGH_PROMPT = """Estimate nutrition for restaurant dishes that a nutrition database does not
cover. For each dish give low / typical / high kcal and protein (grams) for ONE full restaurant
order, the order weight in grams, the portion category, the allergen/diet flags that apply
(use "other_meat" for duck, lamb, goose and similar) and the tags spicy/fried/raw if they apply.
Make the range wide enough to cover common restaurant versions. Use the exact dish ids given."""


def _rough_to_estimate(r: RoughEstimate, profile: str) -> dict | None:
    kcal = [r.kcal_low, r.kcal_typical, r.kcal_high]
    protein = [r.protein_low_g, r.protein_typical_g, r.protein_high_g]
    if not (0 < kcal[0] <= kcal[1] <= kcal[2] <= MAX_KCAL_PER_ORDER and 0 <= protein[0] <= protein[1] <= protein[2] <= MAX_PROTEIN_PER_ORDER):
        return None
    if not 30 <= r.grams_typical <= 2000:
        return None
    category = r.portion_category
    factor = 1.0 if profile == "regular" else PORTION_CATEGORIES[category][profile]
    names = [r.english_name]
    contains = sorted(researcher.contains_flags(names) | set(r.contains))
    assumptions = ["Rough estimate by the LLM for a dish the knowledge base and the recipe researcher could not cover. "
                   "Not computed from a recipe; treat as a guess."]
    if factor != 1.0:
        assumptions.append(f"Scaled x{factor:g} for the {PORTION_PROFILES[profile]['label']} portion profile "
                           f"({category.replace('_', ' ')}).")
    g = r.grams_typical * factor
    return {
        "kb_id": None, "kb_name": r.english_name.lower(), "kb_name_zh": "", "course": category.replace("_", " "),
        "cuisine": "", "tags": sorted(set(r.tags)), "contains": contains,
        "vegetarian": not (set(contains) & MEAT_FLAGS), "confidence": "low",
        "full_serving": {
            "grams": {"low": round(g * 0.8), "typical": round(g), "high": round(g * 1.25)},
            "kcal": dict(zip(("low", "typical", "high"), (v * factor for v in kcal))),
            "protein_g": dict(zip(("low", "typical", "high"), (v * factor for v in protein))),
            "assumptions": assumptions, "basis": "Rough LLM estimate (no recipe)", "label": ASSUMPTION_LABEL,
            "portion": {"profile": profile, "category": category, "factor": factor,
                        "basis": PORTION_CATEGORIES[category]["basis"], "usda_restaurant_references": []},
        },
    }


def _short(e: BaseException) -> str:
    return " ".join(str(e).split())[:TRAIL_TEXT_CHARS] or type(e).__name__


def _rough_call(llm, trace: Trace, messages: list[dict]) -> RoughEstimates:
    """One rough-estimate call; on a temporary error (5xx, rate limit) one retry, only if at least
    MIN_RETRY_SECONDS of the ROUGH_TIMEOUT_SECONDS budget is left. The retry gets only what is left."""
    deadline = time.monotonic() + ROUGH_TIMEOUT_SECONDS
    try:
        return structured(llm, trace, "rough_estimate", messages, RoughEstimates, retries=0, timeout=ROUGH_TIMEOUT_SECONDS)
    except Exception as e:
        left = deadline - time.monotonic()
        if not is_transient(e) or left < MIN_RETRY_SECONDS:
            raise
        return structured(llm, trace, "rough_estimate", messages, RoughEstimates, retries=0, timeout=left)


def _research_one(llm, trace: Trace, dish: Dish, profile: str):
    recipe, sources, cached = researcher.research(llm, trace, dish.name_en, dish.name_original, dish.description)
    est = researcher.to_estimate(recipe, profile)
    est["sources"] = sources
    est["kb_name_zh"] = dish.name_original if dish.name_original != dish.name_en else ""
    return est, cached


def fill_missing(dishes: list[Dish], records: dict[str, dict], llm, trace: Trace, portion_profile: str = "regular") -> dict:
    """Give every dish with no estimate a researched or rough one, in place. Returns a summary."""
    missing = [d for d in dishes if records.get(d.id, {}).get("estimate") is None]
    summary = {"attempted": len(missing), "researched": 0, "rough": 0, "unestimated": 0, "cache_hits": 0}
    if not missing:
        return summary
    calls_before = len(trace.calls)

    # 1. Researcher, one call per dish, in parallel. A thread still running after the timeout is
    # abandoned (its result is ignored), so the pipeline never waits longer than about 8 s here.
    still = []
    pool = ThreadPoolExecutor(max_workers=min(4, len(missing)))
    futures = {d.id: pool.submit(_research_one, llm, trace, d, portion_profile) for d in missing}
    for d in missing:
        rec = records.setdefault(d.id, {"method": None, "candidates": [], "caveat": "", "estimate": None})
        rec.setdefault("fallback_trail", [])
        try:
            est, cached = futures[d.id].result(timeout=researcher.current_timeout() + 1)
            rec.update(method="researched", estimate=est)
            rec["fallback_trail"].append("researcher: ok" + (" (cached)" if cached else ""))
            summary["researched"] += 1
            summary["cache_hits"] += cached
        except FutureTimeout:
            rec["fallback_trail"].append("researcher: timed out")
            still.append(d)
        except Exception as e:  # ResearchError or anything unexpected: next step
            rec["fallback_trail"].append(f"researcher: {_short(e)}")
            still.append(d)
    pool.shutdown(wait=False, cancel_futures=True)

    # 2. One batched rough estimate for whatever is left.
    if still:
        payload = [{"dish_id": d.id, "menu_name": d.name_original, "english_name": d.name_en,
                    "menu_description": d.description} for d in still]
        messages = [{"role": "system", "content": ROUGH_PROMPT}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        try:
            out = _rough_call(llm, trace, messages)
            by_id = {e.dish_id: e for e in out.estimates}
        except Exception as e:
            by_id = {}
            for d in still:
                records[d.id]["fallback_trail"].append(f"rough estimate: {_short(e)}")
        for d in still:
            rec = records[d.id]
            r = by_id.get(d.id)
            est = _rough_to_estimate(r, portion_profile) if r else None
            if est is not None:
                est["sources"] = []
                est["kb_name_zh"] = d.name_original if d.name_original != d.name_en else ""
                rec.update(method="llm_estimate", estimate=est)
                rec["fallback_trail"].append("rough estimate: ok")
                summary["rough"] += 1
            else:
                if by_id:
                    rec["fallback_trail"].append("rough estimate: missing or out of range")
                summary["unestimated"] += 1

    new_calls = trace.calls[calls_before:]
    summary["tokens"] = sum(c.prompt_tokens + c.completion_tokens for c in new_calls)
    summary["llm_calls"] = len(new_calls)
    return summary
