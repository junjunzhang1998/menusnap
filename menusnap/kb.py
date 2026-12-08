"""The 41-dish knowledge base and the nutrition numbers for one full serving of each dish.

Numbers come from Project 1's code: estimate_portion_size turns a serving into grams,
template_lines scales a recipe to those grams, and get_food_nutrition gives per-100 g values.
MenuSnap adds protein low/typical/high (Project 1 reported protein at the typical portion only).

USDA values come from committed snapshots (Project 1's plus data/extra_foods.json), never a live
call, so the same menu always gives the same numbers.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from menusnap import p1

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ASSUMPTION_LABEL = "assumption - needs verification"

_kb_raw = json.loads((DATA_DIR / "kb_dishes.json").read_text(encoding="utf-8"))["dishes"]
_extra_raw = json.loads((DATA_DIR / "extra_foods.json").read_text(encoding="utf-8"))["foods"]

# --- ingredients -------------------------------------------------------------------------------

EXTRA_FOODS = {name: food for name, food in _extra_raw.items()}
EXTRA_ALIASES = {}
for _name, _food in EXTRA_FOODS.items():
    EXTRA_ALIASES[_name] = _name
    for _alias in _food.get("aliases", []):
        EXTRA_ALIASES[_alias.lower()] = _name


def _snapshot_result(name: str, food: dict, note: str) -> dict:
    """The dict p1.get_food_nutrition returns, built from a snapshot record."""
    return {
        "food_name": name,
        "matched_description": food["description"],
        "per_100g": food["per_100g"],
        "match_quality": "exact",
        "source": f"USDA FoodData Central ({note})",
        "fdc_id": food["fdc_id"],
    }


def food_per_100g(name: str) -> dict:
    """Per-100 g nutrition for one ingredient, as p1.get_food_nutrition returns it.

    Pinned Project 1 foods go through p1.get_food_nutrition with its cache pre-filled from the
    committed snapshot, so no network call is made. MenuSnap's extra foods come from
    data/extra_foods.json. Raises KeyError for anything else: the knowledge base only uses
    foods with a pinned USDA FDC ID.
    """
    key = " ".join(name.lower().split())
    if key in EXTRA_ALIASES:
        canonical = EXTRA_ALIASES[key]
        return _snapshot_result(canonical, EXTRA_FOODS[canonical], "MenuSnap snapshot")
    canonical = p1.normalize_food_name(name)
    if canonical not in p1.PINNED_FOODS:
        raise KeyError(f"'{name}' is not a pinned ingredient")
    # Pre-fill Project 1's cache so get_food_nutrition answers from the snapshot. The cache can
    # be cleared (Project 1's tests do), so this is checked on every call.
    p1.tools.nutrition_cache.setdefault(canonical, _snapshot_result(canonical, p1.SNAPSHOT[canonical], "Project 1 snapshot"))
    return p1.get_food_nutrition(canonical)


# --- dishes -------------------------------------------------------------------------------------

# Derived from ingredient names, so a recipe change updates them. "meat" flags make a dish
# not vegetarian; "fish stock" is a tag in kb_dishes.json for dishes whose broth uses fish.
CONTAINS_RULES = {
    "pork": ["pork", "lard"],
    "beef": ["beef"],
    "chicken": ["chicken"],
    "shellfish": ["shrimp", "prawn"],
    "fish": ["salmon", "tuna", "fish cake"],
    "egg": ["egg"],
    "peanuts": ["peanut"],
    "sesame": ["sesame"],
    "soy": ["soy sauce", "tofu", "miso", "edamame", "gochujang"],
    "gluten": ["wheat", "flour", "soy sauce", "gochujang"],
}
# "other_meat" (duck, lamb, ...) never comes from a knowledge-base recipe; researched and LLM-estimated
# dishes can carry it (menusnap/agents/researcher.py), and it still makes a dish not vegetarian.
MEAT_FLAGS = {"pork", "beef", "chicken", "shellfish", "fish", "other_meat"}


def _contains(recipe: dict, tags: list[str]) -> list[str]:
    names = [i["name"].lower() for i in recipe["ingredients"]] + [recipe["oil"]["name"].lower()]
    if recipe["oil"]["grams_high"] == 0:
        names.pop()
    # Whole words with an optional plural, so "egg" never matches "eggplant".
    flags = {
        flag for flag, words in CONTAINS_RULES.items()
        if any(re.search(r"\b" + re.escape(w) + r"s?\b", n) for n in names for w in words)
    }
    if "fish stock" in tags:
        flags.add("fish")
    return sorted(flags)


def _build_kb() -> dict[str, dict]:
    kb = {}
    for raw in _kb_raw:
        entry = dict(raw)
        if "p1_recipe" in entry:
            key = entry["p1_recipe"]
            entry["recipe"] = p1.P1_RECIPES[key]
            p1_aliases = [key] + p1.P1_DISHES[key]["aliases"]
            entry["aliases"] = list(dict.fromkeys(p1_aliases + entry["aliases"]))
            entry["basis"] = f"Project 1 recipe '{key}'"
        else:
            entry["basis"] = "MenuSnap knowledge-base recipe"
        entry["contains"] = _contains(entry["recipe"], entry["tags"])
        entry["vegetarian"] = not (set(entry["contains"]) & MEAT_FLAGS)
        kb[entry["id"]] = entry
    return kb


KB = _build_kb()


def all_names(entry: dict) -> list[str]:
    """Every way the dish is written: English name, Chinese name, aliases."""
    return list(dict.fromkeys([entry["name_en"], entry["name_zh"]] + entry["aliases"]))


# --- portion profiles -----------------------------------------------------------------------------
# A profile scales a dish's Regular serving by one factor for the dish's category
# (data/portion_profiles.json). Regular = factor 1, so it reproduces the original estimates.

_profiles_raw = json.loads((DATA_DIR / "portion_profiles.json").read_text(encoding="utf-8"))
PORTION_PROFILES = _profiles_raw["profiles"]
DEFAULT_PROFILE = _profiles_raw["default_profile"]
PORTION_CATEGORIES = _profiles_raw["categories"]
DISH_PORTION_CATEGORY = _profiles_raw["dish_category"]

_refs_raw = json.loads((DATA_DIR / "restaurant_portion_references.json").read_text(encoding="utf-8"))["references"]
USDA_RESTAURANT_REFS: dict[str, list[dict]] = {}
for _r in _refs_raw:
    if _r["menusnap_dish_id"] and _r["match_quality"] in ("direct", "partial"):
        USDA_RESTAURANT_REFS.setdefault(_r["menusnap_dish_id"], []).append({
            "fdc_id": _r["fdc_id"], "description": _r["usda_description"], "match_quality": _r["match_quality"],
            "order_grams": _r["order_portion"]["gram_weight"] if _r["order_portion"] else None,
            "order_samples": _r["order_portion"]["data_points"] if _r["order_portion"] else None,
            "per_order": _r["per_order"], "kcal_per_100g": _r["kcal_per_100g"]["per_100g"],
            "protein_per_100g": _r["protein_per_100g"]["per_100g"], "source_url": _r["source_url"],
            "limitations": _r["limitations"],
        })


def portion_factor(dish_id: str, profile: str = DEFAULT_PROFILE) -> float:
    """How much a profile scales this dish's Regular serving (1.0 for Regular and fixed-size dishes)."""
    if profile not in PORTION_PROFILES:
        raise ValueError(f"unknown portion profile '{profile}'")
    if profile == "regular":
        return 1.0
    return PORTION_CATEGORIES[DISH_PORTION_CATEGORY[dish_id]][profile]


def serving_grams(entry: dict, profile: str = DEFAULT_PROFILE) -> tuple[float, float, str]:
    """(grams_low, grams_high, assumption) for one full restaurant order under a portion profile."""
    serving = entry["serving"]
    if "grams_low" in serving:
        low, high, note = serving["grams_low"], serving["grams_high"], f"Serving: {serving['note']}"
    else:
        food = serving.get("portion_as") or entry.get("p1_recipe") or entry["name_en"]
        result = json.loads(p1.estimate_portion_size(food, serving["quantity"], serving["unit"]))
        if "error" in result:
            raise ValueError(f"{entry['id']}: {result['error']}")
        low, high, note = result["grams_low"], result["grams_high"], f"Serving: {result['assumption']}"
    factor = portion_factor(entry["id"], profile)
    if factor != 1.0:
        note += (f" Scaled x{factor:g} for the {PORTION_PROFILES[profile]['label']} portion profile "
                 f"({DISH_PORTION_CATEGORY[entry['id']].replace('_', ' ')}): {low * factor:g}-{high * factor:g} g.")
    return low * factor, high * factor, note


def _range(low: float, typical: float, high: float) -> dict:
    return {"low": low, "typical": typical, "high": high}


@lru_cache(maxsize=None)
def full_serving_nutrition(dish_id: str, profile: str = DEFAULT_PROFILE) -> dict:
    """kcal and protein (low/typical/high) for one full order, with the assumptions behind them.

    low = small portion with little oil, high = large portion with a lot of oil, as in Project 1.
    The order weight comes from the portion profile; the recipe's composition never changes.
    """
    entry = KB[dish_id]
    grams_low, grams_high, serving_note = serving_grams(entry, profile)
    lines, assumptions = p1.template_lines(entry["recipe"], grams_low, grams_high, "unknown")
    kcal = [0.0, 0.0, 0.0]
    protein = [0.0, 0.0, 0.0]
    for line in lines:
        if p1.is_water(line["name"]):
            continue
        per_100g = food_per_100g(line["name"])["per_100g"]
        for i, key in enumerate(("low", "typical", "high")):
            kcal[i] += line[key] * per_100g["calories_kcal"] / 100
            protein[i] += line[key] * per_100g["protein_g"] / 100
    category = DISH_PORTION_CATEGORY[dish_id]
    return {
        "grams": {"low": round(grams_low), "typical": round((grams_low + grams_high) / 2), "high": round(grams_high)},
        "kcal": _range(*kcal),
        "protein_g": _range(*protein),
        "assumptions": [serving_note] + assumptions,
        "basis": entry["basis"],
        "label": ASSUMPTION_LABEL,
        "portion": {
            "profile": profile,
            "category": category,
            "factor": portion_factor(dish_id, profile),
            "basis": PORTION_CATEGORIES[category]["basis"],
            "usda_restaurant_references": USDA_RESTAURANT_REFS.get(dish_id, []),
        },
    }
