"""Knowledge base and nutrition numbers (reusing Project 1's functions)."""

import json

import pytest

from menusnap import p1
from menusnap.kb import ASSUMPTION_LABEL, KB, food_per_100g, full_serving_nutrition, serving_grams
from menusnap.retrieval import INDEX_PATH, doc_text


def test_kb_has_41_dishes_with_15_from_project_1():
    assert len(KB) == 41
    assert sum("p1_recipe" in e for e in KB.values()) == 15
    assert {e["p1_recipe"] for e in KB.values() if "p1_recipe" in e} == set(p1.P1_RECIPES)


def test_every_dish_is_bilingual():
    for entry in KB.values():
        assert entry["name_en"] and entry["name_zh"], entry["id"]
        assert any("一" <= c <= "鿿" for c in entry["name_zh"]), entry["id"]


def test_p1_aliases_are_merged():
    assert "麻婆豆腐" in KB["mapo_tofu"]["aliases"]
    assert "jiaozi" in KB["dumplings"]["aliases"]  # from Project 1's foods.json


@pytest.mark.parametrize("kb_id", sorted(KB))
def test_every_ingredient_has_pinned_usda_data(kb_id):
    recipe = KB[kb_id]["recipe"]
    for item in recipe["ingredients"] + [recipe["oil"]]:
        if item["name"] == "water":
            continue
        food = food_per_100g(item["name"])
        assert food["fdc_id"] and food["per_100g"]["calories_kcal"] >= 0


@pytest.mark.parametrize("kb_id", sorted(KB))
def test_full_serving_ranges_are_ordered_and_labeled(kb_id):
    n = full_serving_nutrition(kb_id)
    for key in ("kcal", "protein_g"):
        assert n[key]["low"] <= n[key]["typical"] <= n[key]["high"], (kb_id, key)
    assert n["kcal"]["low"] > 0
    assert n["label"] == ASSUMPTION_LABEL
    assert n["assumptions"]
    # kcal per 100 g within what real food can be (water-heavy soup to fried dough)
    grams_mid = (n["grams"]["low"] + n["grams"]["high"]) / 2
    assert 15 <= 100 * n["kcal"]["typical"] / grams_mid <= 500, kb_id


def test_template_dish_matches_project_1_estimate_tool():
    """MenuSnap's kcal for a Project 1 recipe equals Project 1's own estimate_dish_nutrition."""
    low, high, _ = serving_grams(KB["mapo_tofu"])
    p1_result = json.loads(p1.tools.estimate_dish_nutrition("mapo tofu", low, high))
    ours = full_serving_nutrition("mapo_tofu")
    assert round(ours["kcal"]["low"]) == p1_result["calories"]["low"]
    assert round(ours["kcal"]["typical"]) == p1_result["calories"]["typical"]
    assert round(ours["kcal"]["high"]) == p1_result["calories"]["high"]
    assert round(ours["protein_g"]["typical"]) == p1_result["protein_g"]


def test_serving_uses_project_1_portion_rules():
    low, high, note = serving_grams(KB["ramen"])
    portion = json.loads(p1.estimate_portion_size("ramen", 1, "bowl"))
    assert (low, high) == (portion["grams_low"], portion["grams_high"])
    assert "bowl" in note


def test_food_lookup_survives_project_1_cache_clear():
    p1.tools.nutrition_cache.clear()
    assert food_per_100g("tofu")["food_name"] == "firm tofu"  # alias via normalize_food_name
    assert food_per_100g("米粉")["food_name"] == "rice noodles"  # MenuSnap extra food alias


def test_unknown_ingredient_raises():
    with pytest.raises(KeyError):
        food_per_100g("unobtainium")


def test_contains_flags_use_whole_words():
    assert "egg" not in KB["fish_fragrant_eggplant"]["contains"]
    assert "pork" in KB["fish_fragrant_eggplant"]["contains"]
    assert "peanuts" in KB["kung_pao_chicken"]["contains"]
    assert KB["edamame"]["vegetarian"] and KB["cucumber_salad"]["vegetarian"]
    assert not KB["miso_soup"]["vegetarian"]  # dashi is fish stock
    assert not KB["mapo_tofu"]["vegetarian"]


def test_committed_index_matches_knowledge_base():
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    assert [d["id"] for d in index["docs"]] == list(KB)
    for doc in index["docs"]:
        assert doc["text"] == doc_text(KB[doc["id"]]), f"{doc['id']}: re-run scripts/build_kb_index.py"
    assert len(index["vectors"]) == len(KB) and len(index["vectors"][0]) == index["dim"]
