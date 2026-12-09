"""Recipe researcher agent: used only for a dish the knowledge base has no match for.

One Gemini call with Google Search grounding (the same Vertex setup and service account as every
other call) and structured output returns a typical recipe for one restaurant order: ingredients
with grams, plus the URLs the model used. The model never does nutrition math. Python looks up
every ingredient in the committed USDA snapshots (Project 1's pinned foods plus MenuSnap's extra
foods, the same data as the knowledge base) and adds up kcal and protein.

Rules:
- The model gives each ingredient's real name plus, optionally, the snapshot food it is the same
  as. Python accepts that mapping only if the real name contains every word of the snapshot name
  ("boneless chicken thigh" -> "chicken thigh"), or both are oils. In the live eval the model
  mapped "duck" to "chicken thigh" and "chicken broth" to "beef broth"; this rule refuses both.
- A name that is not a snapshot food but ends with exactly one ("whole duck" -> duck) uses that
  food. If more than one snapshot food appears in the name, or the food is not the last words
  ("egg noodles" is not egg, "potato starch" is not potato), there is no match.
- Broth or stock with no snapshot entry counts as water (a few kcal per 100 g), and is named.
- Ingredient names that are not in the snapshots are dropped if together they are at most
  MAX_UNKNOWN_SHARE of the order's weight (named in the assumptions); more than that and the
  recipe is rejected, because the main ingredient would be missing from the totals.
- low / high: the food at x0.8 / x1.25 and the oil at x0.6 / x1.5, then the portion profile's
  factor for the category the model picked. Confidence is always "medium".
- Successful recipes are cached in memory per dish name, so a repeat run costs no tokens.
- Every failure raises ResearchError; the caller moves on to the next step.

Note on sources: with structured output on, Vertex returns no grounding chunks (only the search
queries), so the URLs are the ones the model wrote in its JSON. They are shown as cited by the
model and are not fetched or checked.
"""

import re
import threading
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from menusnap import p1
from menusnap.kb import (ASSUMPTION_LABEL, CONTAINS_RULES, EXTRA_FOODS, MEAT_FLAGS, PORTION_CATEGORIES,
                         PORTION_PROFILES, food_per_100g)
from menusnap.llm import Trace

TIMEOUT_SECONDS = 8.0
FIRST_CALL_TIMEOUT_SECONDS = 15.0  # a cold process (auth, connection setup) is slow on its first call
WARMUP_DISH = ("Moo Goo Gai Pan", "蘑菇鸡片")
MAX_UNKNOWN_SHARE = 0.15
MIN_ORDER_GRAMS, MAX_ORDER_GRAMS = 80, 1500
LOW_FOOD, HIGH_FOOD = 0.8, 1.25
LOW_OIL, HIGH_OIL = 0.6, 1.5
CONFIDENCE = "medium"

CategoryName = Literal[tuple(PORTION_CATEGORIES)]  # plated_entree, noodle_plate, ..., fixed
Flag = Literal[tuple(list(CONTAINS_RULES) + ["other_meat"])]
AvoidTag = Literal["spicy", "fried", "raw"]

# Ingredient words the knowledge-base rules (kb.CONTAINS_RULES) do not cover, because no
# knowledge-base recipe uses them. Researched recipes can, so they are flagged here as well.
EXTRA_CONTAINS = {
    "pork": ["bacon", "ham", "sausage", "char siu", "lard"],
    "beef": ["oxtail", "brisket", "steak"],
    "chicken": ["chicken"],
    "shellfish": ["crab", "lobster", "scallop", "squid", "clam", "mussel", "oyster", "calamari", "octopus"],
    "fish": ["fish", "cod", "anchovy", "anchovies", "tilapia", "mackerel", "eel", "bonito"],
    "egg": ["egg"],
    "other_meat": ["duck", "goose", "lamb", "mutton", "goat", "turkey", "quail", "venison"],
    "soy": ["hoisin", "bean paste", "doubanjiang", "black bean sauce"],
    "gluten": ["hoisin", "pancake", "egg noodle", "wheat noodle", "dumpling wrapper", "wonton wrapper"],
}


class ResearchedIngredient(BaseModel):
    name: str = Field(description="The ingredient as the recipe names it, e.g. 'duck', 'chicken broth', 'boneless chicken thigh'.")
    usda_name: str | None = Field(default=None, description="The name from the allowed list that is the SAME food, or null.")
    grams: float = Field(description="Grams in one restaurant order, as served (cooked weight for rice and noodles).")


class ResearchedRecipe(BaseModel):
    english_name: str = Field(description="The dish's usual English name.")
    portion_category: CategoryName = Field(description="The portion category that fits one order of this dish.")
    ingredients: list[ResearchedIngredient] = Field(description="Every ingredient of one restaurant order, oil included.")
    contains: list[Flag] = Field(default_factory=list, description="Allergen / diet flags that apply.")
    tags: list[AvoidTag] = Field(default_factory=list, description="Only the ones that apply: spicy, fried, raw.")
    source_urls: list[str] = Field(default_factory=list, description="URLs of the recipe pages you used.")
    notes: str = Field(default="", description="One short sentence on how restaurant versions vary.")


class ResearchError(Exception):
    pass


# --- prompt ---------------------------------------------------------------------------------------

ALLOWED_NAMES = sorted(set(p1.PINNED_FOODS) | set(EXTRA_FOODS))

PROMPT = """You research recipes for a nutrition app. Use Google Search to find how restaurants
typically make the dish below, then return ONE typical recipe for one restaurant order (what one
person is served), as JSON for the schema.
- Give every ingredient with grams per order, as served. Include the cooking oil as an ingredient.
- `name` is the ingredient as the recipe names it. Set `usda_name` only when the ingredient is
  the same food as one of these names: {allowed}.
  Same food: "vegetable oil" -> "cooking oil", "scallions" -> "scallion". Not the same food:
  duck is not chicken, chicken broth is not beef broth. If none is the same food, use null.
- source_urls: the pages you actually used. Do not invent URLs.
- Do not give calories or other nutrition numbers.""".format(allowed=", ".join(ALLOWED_NAMES))


# --- cache ----------------------------------------------------------------------------------------

_cache: dict[str, tuple[ResearchedRecipe, list[dict]]] = {}
_cache_lock = threading.Lock()


_first_call_done = threading.Event()


def current_timeout() -> float:
    """FIRST_CALL_TIMEOUT_SECONDS until the process's first researcher call has finished, then
    TIMEOUT_SECONDS. Calls made while the first one is still running also get the longer timeout."""
    return TIMEOUT_SECONDS if _first_call_done.is_set() else FIRST_CALL_TIMEOUT_SECONDS


def reset_first_call(done: bool) -> None:
    """For tests: mark the process as warm (done=True) or cold."""
    _first_call_done.set() if done else _first_call_done.clear()


def warm_up(llm) -> None:
    """One background researcher call at startup, so the first user request finds a warm process.
    Any error is ignored; a success is cached like any other recipe."""
    try:
        research(llm, Trace(), *WARMUP_DISH)
    except Exception:
        pass


def cache_key(name_en: str, name_original: str) -> str:
    return " ".join((name_en or name_original).lower().split())


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


# --- the agent call --------------------------------------------------------------------------------


def _sources(recipe: ResearchedRecipe, grounding: list) -> list[dict]:
    """Model-cited URLs (http/https only, deduplicated), plus any grounding chunks Vertex returned."""
    out, seen = [], set()
    for g in grounding:
        for chunk in g.get("groundingChunks") or []:
            web = chunk.get("web") or {}
            if web.get("uri") and web["uri"] not in seen:
                seen.add(web["uri"])
                out.append({"url": web["uri"], "title": web.get("title", ""), "kind": "grounding"})
    for url in recipe.source_urls:
        url = url.strip()
        if re.match(r"^https?://[^\s/]+\.[^\s]+", url) and url not in seen:
            seen.add(url)
            out.append({"url": url, "title": "", "kind": "cited by the model"})
    return out


def research(llm, trace: Trace, name_en: str, name_original: str, description: str = "") -> tuple[ResearchedRecipe, list[dict], bool]:
    """(recipe, sources, from_cache). Raises ResearchError on any failure."""
    key = cache_key(name_en, name_original)
    with _cache_lock:
        if key in _cache:
            recipe, sources = _cache[key]
            return recipe, sources, True
    dish = f"{name_en}" + (f" ({name_original})" if name_original and name_original != name_en else "")
    if description:
        dish += f". Menu description: {description}"
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": f"Dish: {dish}"}]
    try:
        try:
            reply = llm.chat(trace, "research", messages, response_format=ResearchedRecipe,
                             tools=[{"googleSearch": {}}], timeout=current_timeout())
        finally:
            _first_call_done.set()
        text = (reply.content or "").strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        recipe = ResearchedRecipe.model_validate_json(text)
    except ValidationError as e:
        raise ResearchError(f"invalid recipe JSON ({str(e)[:120]})") from e
    except Exception as e:  # timeouts, provider errors, fakes that do not know this stage
        raise ResearchError(f"{type(e).__name__}: {str(e)[:160]}") from e
    sources = _sources(recipe, getattr(reply, "grounding", []) or [])
    to_estimate(recipe, "regular")  # raises ResearchError before a bad recipe is cached
    with _cache_lock:
        _cache[key] = (recipe, sources)
    return recipe, sources, False


# --- Python does the math --------------------------------------------------------------------------


def _words(text: str) -> set[str]:
    return p1.tools.content_words(text)


def _snapshot(name: str) -> dict | None:
    for candidate in (name, re.sub(r"(?<=[a-z])s$", "", name.strip().lower())):
        try:
            return food_per_100g(candidate)
        except KeyError:
            continue
    return None


def _norm(text: str) -> str:
    return " ".join(re.sub(r"(?<=[a-z])s$", "", w) for w in text.lower().split())


SNAPSHOT_FOODS = {_norm(n): n for n in list(p1.SNAPSHOT) + list(EXTRA_FOODS)}


def _contained_food(name: str) -> str | None:
    """The one snapshot food whose name the ingredient name ends with ("whole duck" -> "duck").
    None if no food or more than one food appears anywhere in the name."""
    n = f" {_norm(name)} "
    hits = [food for norm, food in SNAPSHOT_FOODS.items() if f" {norm} " in n]
    if len(hits) != 1:
        return None
    return hits[0] if n.endswith(f" {_norm(hits[0])} ") else None


def _lookup(ing: "ResearchedIngredient") -> tuple[dict | None, str]:
    """(per-100 g food or None, the name used). The real name first (it may be a snapshot alias);
    then the one snapshot food the real name ends with; then the model's usda_name, only if the
    real name covers its words or both are oils."""
    food = _snapshot(ing.name)
    if food is not None:
        return food, ing.name
    contained = _contained_food(ing.name)
    if contained is not None:
        return food_per_100g(contained), contained
    if ing.usda_name:
        both_oil = "oil" in _words(ing.name) and "oil" in _words(ing.usda_name)
        if both_oil or (_words(ing.usda_name) and _words(ing.usda_name) <= _words(ing.name)):
            food = _snapshot(ing.usda_name)
            if food is not None:
                return food, ing.usda_name
    return None, ing.name


BROTH_WORDS = {"broth", "stock"}


def contains_flags(names: list[str]) -> set[str]:
    flags = set()
    for flag, words in list(CONTAINS_RULES.items()) + list(EXTRA_CONTAINS.items()):
        for w in words:
            if any(re.search(r"\b" + re.escape(w) + r"s?\b", n.lower()) for n in names):
                flags.add(flag)
    if any(re.search(r"\boyster sauce\b", n.lower()) for n in names):
        flags.add("shellfish")
    return flags


def to_estimate(recipe: ResearchedRecipe, profile: str) -> dict:
    """The estimate record (same shape as a knowledge-base one), totalled from USDA snapshots."""
    if not recipe.ingredients:
        raise ResearchError("recipe has no ingredients")
    total = sum(max(i.grams, 0) for i in recipe.ingredients)
    if not MIN_ORDER_GRAMS <= total <= MAX_ORDER_GRAMS:
        raise ResearchError(f"order weight {total:.0f} g is outside {MIN_ORDER_GRAMS}-{MAX_ORDER_GRAMS} g")

    kcal = {"low": 0.0, "typical": 0.0, "high": 0.0}
    protein = {"low": 0.0, "typical": 0.0, "high": 0.0}
    used, unknown, oil_g, as_water = [], [], 0.0, []
    for ing in recipe.ingredients:
        if ing.grams <= 0:
            continue
        if p1.is_water(ing.name):
            used.append(f"water {ing.grams:g} g")
            continue
        food, used_name = _lookup(ing)
        if food is None:
            if _words(ing.name) & BROTH_WORDS:
                as_water.append(f"{ing.name} {ing.grams:g} g")
                continue
            unknown.append(ing)
            continue
        is_oil = p1.normalize_food_name(used_name) in p1.tools.OIL_INGREDIENTS
        lo, hi = (LOW_OIL, HIGH_OIL) if is_oil else (LOW_FOOD, HIGH_FOOD)
        oil_g += ing.grams if is_oil else 0
        per = food["per_100g"]
        for key, f in (("low", lo), ("typical", 1.0), ("high", hi)):
            kcal[key] += ing.grams * f * per["calories_kcal"] / 100
            protein[key] += ing.grams * f * per["protein_g"] / 100
        used.append(f"{ing.name} {ing.grams:g} g (USDA: {food['matched_description']})")
    if as_water:
        used.append("counted as water (no snapshot entry; broth adds only a few kcal): " + ", ".join(as_water))

    unknown_g = sum(i.grams for i in unknown)
    if unknown_g > MAX_UNKNOWN_SHARE * total:
        names = ", ".join(f"{i.name} {i.grams:g} g" for i in unknown)
        raise ResearchError(f"{unknown_g / total:.0%} of the order has no USDA snapshot entry ({names})")

    category = recipe.portion_category
    factor = 1.0 if profile == "regular" else PORTION_CATEGORIES[category][profile]
    for d in (kcal, protein):
        for key in d:
            d[key] *= factor
    food_g = total - oil_g
    grams = {"low": round((food_g * LOW_FOOD + oil_g * LOW_OIL) * factor), "typical": round(total * factor),
             "high": round((food_g * HIGH_FOOD + oil_g * HIGH_OIL) * factor)}

    names = [i.name for i in recipe.ingredients]  # real names, so "chicken broth" flags chicken, not beef
    contains = sorted(contains_flags(names) | set(recipe.contains))
    assumptions = [
        f"Researched recipe (Google Search grounding): one order of about {total:.0f} g. Ingredients: " + "; ".join(used) + ".",
        f"Range: food x{LOW_FOOD}-x{HIGH_FOOD}, oil x{LOW_OIL}-x{HIGH_OIL} around the typical recipe.",
    ]
    if unknown:
        assumptions.append("Left out (no USDA snapshot entry, " + f"{unknown_g / total:.0%} of the weight): "
                           + ", ".join(f"{i.name} {i.grams:g} g" for i in unknown) + ".")
    if factor != 1.0:
        assumptions.append(f"Scaled x{factor:g} for the {PORTION_PROFILES[profile]['label']} portion profile "
                           f"({category.replace('_', ' ')}).")
    if recipe.notes:
        assumptions.append(recipe.notes)
    return {
        "kb_id": None,
        "kb_name": recipe.english_name.lower(),
        "kb_name_zh": "",
        "course": category.replace("_", " "),
        "cuisine": "",
        "tags": sorted(set(recipe.tags)),
        "contains": contains,
        "vegetarian": not (set(contains) & MEAT_FLAGS),
        "confidence": CONFIDENCE,
        "full_serving": {
            "grams": grams,
            "kcal": kcal,
            "protein_g": protein,
            "assumptions": assumptions,
            "basis": "Researched recipe, totalled from USDA snapshots",
            "label": ASSUMPTION_LABEL,
            "portion": {"profile": profile, "category": category, "factor": factor,
                        "basis": PORTION_CATEGORIES[category]["basis"], "usda_restaurant_references": []},
        },
    }
