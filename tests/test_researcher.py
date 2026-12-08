"""Recipe researcher and the no-KB-match fallback (all mocked: FakeLLM, no network)."""

import time

import pytest

from conftest import dishes_from
from eval.fakes import CANNED_RECIPES, make_fake_llm
from menusnap.agents import researcher
from menusnap.agents.researcher import ResearchedIngredient, ResearchedRecipe, ResearchError, to_estimate
from menusnap.fallback import RoughEstimate, RoughEstimates, fill_missing
from menusnap.kb import food_per_100g
from menusnap.llm import FakeLLM, Trace
from menusnap.pipeline import run
from menusnap.schemas import Goals

MGGP = CANNED_RECIPES["moo goo gai pan"]


def recipe(*items, category="plated_entree", **kw) -> ResearchedRecipe:
    return ResearchedRecipe(english_name="Test Dish", portion_category=category,
                            ingredients=[ResearchedIngredient(name=n, grams=g) for n, g in items], **kw)


def llm_answering(research=None, rough=None, log=None):
    """research(dish_text) -> ResearchedRecipe or raises; rough(payload) -> RoughEstimates or raises."""
    import json

    def handler(stage, messages, rf, tools):
        if log is not None:
            log.append((stage, tools))
        if stage == "research":
            return research(messages[-1]["content"])
        if stage == "rough_estimate":
            return rough(json.loads(messages[-1]["content"]))
        raise AssertionError(stage)
    return FakeLLM(handler)


def fail(*_):
    raise RuntimeError("boom")


# --- Python does the math ---------------------------------------------------------------------------


def test_totals_come_from_usda_snapshots_not_the_model():
    est = to_estimate(MGGP, "regular")
    typical = sum(i.grams * food_per_100g(i.name)["per_100g"]["calories_kcal"] / 100
                  for i in MGGP.ingredients if i.name != "water")
    protein = sum(i.grams * food_per_100g(i.name)["per_100g"]["protein_g"] / 100
                  for i in MGGP.ingredients if i.name != "water")
    f = est["full_serving"]
    assert f["kcal"]["typical"] == pytest.approx(typical)
    assert f["protein_g"]["typical"] == pytest.approx(protein)
    assert f["kcal"]["low"] < f["kcal"]["typical"] < f["kcal"]["high"]
    assert est["confidence"] == "medium" and est["kb_id"] is None
    assert est["contains"] == ["chicken", "gluten", "soy"] and not est["vegetarian"]
    # The schema has no field for nutrition numbers: the model cannot supply them.
    assert not {"kcal", "calories", "protein"} & {k.lower() for k in ResearchedRecipe.model_fields}


def test_portion_profile_scales_by_the_chosen_category():
    reg, large = to_estimate(MGGP, "regular"), to_estimate(MGGP, "large")
    assert large["full_serving"]["kcal"]["typical"] == pytest.approx(2.0 * reg["full_serving"]["kcal"]["typical"])
    assert large["full_serving"]["portion"]["factor"] == 2.0


def test_small_unknown_ingredients_are_dropped_and_named():
    est = to_estimate(recipe(("chicken breast", 200), ("bok choy", 100), ("oyster sauce", 15), ("shaoxing wine", 12),
                             ("cooking oil", 10)), "regular")
    text = " ".join(est["full_serving"]["assumptions"])
    left_out = text.split("Left out", 1)[1]
    assert "shaoxing wine" in left_out and "oyster sauce" not in left_out
    assert "shellfish" in est["contains"]  # oyster sauce flags shellfish


def test_unknown_main_ingredient_rejects_the_recipe():
    with pytest.raises(ResearchError, match="no USDA snapshot entry"):
        to_estimate(recipe(("jellyfish", 250), ("scallion", 10), ("sesame oil", 10)), "regular")


def ing(name, grams, usda=None):
    return ResearchedIngredient(name=name, grams=grams, usda_name=usda)


def kcal(name, grams):
    return food_per_100g(name)["per_100g"]["calories_kcal"] * grams / 100


def test_model_swaps_seen_in_the_live_eval_are_refused():
    # Live: the model mapped duck -> chicken thigh. Duck is in the snapshot now, so the real name wins.
    duck = ResearchedRecipe(english_name="Peking Duck", portion_category="plated_entree",
                            ingredients=[ing("duck", 250, "chicken thigh"), ing("wheat flour", 60), ing("scallion", 20)])
    est = to_estimate(duck, "regular")
    assert est["full_serving"]["kcal"]["typical"] == pytest.approx(kcal("duck", 250) + kcal("wheat flour", 60) + kcal("scallion", 20))
    assert "chicken" not in est["contains"] and "other_meat" in est["contains"]
    # A food still missing from the snapshot is never swapped for one that is.
    jelly = ResearchedRecipe(english_name="Jellyfish", portion_category="vegetable_plate",
                             ingredients=[ing("jellyfish", 200, "shrimp"), ing("sesame oil", 10)])
    with pytest.raises(ResearchError, match="jellyfish"):
        to_estimate(jelly, "regular")


def test_chicken_broth_uses_its_own_entry_not_beef_broth():
    r = ResearchedRecipe(english_name="Moo Goo Gai Pan", portion_category="plated_entree",
                         ingredients=[ing("chicken breast", 150), ing("mushroom", 90), ing("chicken broth", 60, "beef broth"),
                                      ing("vegetable oil", 15, "cooking oil")])
    est = to_estimate(r, "regular")
    assert "beef" not in est["contains"] and "chicken" in est["contains"]
    want = kcal("chicken breast", 150) + kcal("mushroom", 90) + kcal("chicken broth", 60) + kcal("cooking oil", 15)
    assert est["full_serving"]["kcal"]["typical"] == pytest.approx(want)  # vegetable oil -> cooking oil accepted


def test_unknown_broth_counts_as_water_never_as_another_broth():
    r = ResearchedRecipe(english_name="X", portion_category="plated_entree",
                         ingredients=[ing("pork belly", 150), ing("napa cabbage", 100), ing("pork bone broth", 80, "beef broth")])
    est = to_estimate(r, "regular")
    assert "beef" not in est["contains"] and "pork" in est["contains"]
    assert "counted as water" in " ".join(est["full_serving"]["assumptions"])
    assert est["full_serving"]["kcal"]["typical"] == pytest.approx(kcal("pork belly", 150) + kcal("napa cabbage", 100))


@pytest.mark.parametrize("name", ["snow peas", "water chestnuts", "bamboo shoots", "hoisin sauce", "duck", "oyster sauce",
                                  "chicken broth", "roast duck", "蚝油"])
def test_grown_snapshot_covers_common_chinese_american_ingredients(name):
    assert food_per_100g(name)["per_100g"]["calories_kcal"] >= 0


def test_hoisin_flags_soy_and_gluten():
    est = to_estimate(recipe(("duck", 200), ("hoisin sauce", 20), ("cucumber", 30)), "regular")
    assert {"soy", "gluten", "other_meat"} <= set(est["contains"])


def test_a_mapping_covered_by_the_real_name_is_accepted():
    est = to_estimate(ResearchedRecipe(english_name="X", portion_category="plated_entree",
                                       ingredients=[ing("boneless chicken thigh", 200, "chicken thigh"), ing("bok choy", 100)]), "regular")
    assert "Left out" not in " ".join(est["full_serving"]["assumptions"])


def test_duck_is_flagged_so_vegetarian_filters_it():
    est = to_estimate(recipe(("duck", 20), ("firm tofu", 200), ("cooking oil", 10)), "regular")
    assert "other_meat" in est["contains"] and not est["vegetarian"]


@pytest.mark.parametrize("items", [[("chicken breast", 20)], [("cooked white rice", 5000)], []])
def test_implausible_order_weight_is_rejected(items):
    with pytest.raises(ResearchError):
        to_estimate(recipe(*items), "regular")


# --- the agent call ---------------------------------------------------------------------------------


def test_research_uses_google_search_and_an_8s_timeout():
    seen = {}

    class Spy(FakeLLM):
        def chat(self, trace, stage, messages, response_format=None, tools=None, tool_choice=None, timeout=None):
            seen.update(stage=stage, tools=tools, timeout=timeout, schema=response_format)
            return super().chat(trace, stage, messages, response_format, tools, tool_choice, timeout)

    llm = Spy(lambda *a: MGGP)
    rec, sources, cached = researcher.research(llm, Trace(), "Moo Goo Gai Pan", "蘑菇鸡片")
    assert seen == {"stage": "research", "tools": [{"googleSearch": {}}], "timeout": 8.0, "schema": ResearchedRecipe}
    assert sources == [{"url": "https://example.org/moo-goo-gai-pan", "title": "", "kind": "cited by the model"}]
    assert not cached


def test_research_is_cached_per_dish_name():
    log = []
    llm = llm_answering(research=lambda _: MGGP, log=log)
    researcher.research(llm, Trace(), "Moo Goo Gai Pan", "蘑菇鸡片")
    _, _, cached = researcher.research(llm, Trace(), "  moo goo GAI pan ", "")
    assert cached and len(log) == 1


def test_failed_research_is_not_cached():
    log = []
    with pytest.raises(ResearchError):
        researcher.research(llm_answering(research=fail, log=log), Trace(), "Moo Goo Gai Pan", "")
    researcher.research(llm_answering(research=lambda _: MGGP, log=log), Trace(), "Moo Goo Gai Pan", "")
    assert len(log) == 2


def test_bad_urls_are_dropped():
    r = MGGP.model_copy(update={"source_urls": ["not a url", "javascript:alert(1)", "https://ok.example.com/x", "https://ok.example.com/x"]})
    _, sources, _ = researcher.research(llm_answering(research=lambda _: r), Trace(), "Moo Goo Gai Pan", "")
    assert [s["url"] for s in sources] == ["https://ok.example.com/x"]


# --- the fallback chain -----------------------------------------------------------------------------

ROUGH_DUCK = RoughEstimate(dish_id="d1", english_name="Peking Duck", portion_category="plated_entree", kcal_low=600,
                           kcal_typical=800, kcal_high=1000, protein_low_g=30, protein_typical_g=40, protein_high_g=50,
                           grams_typical=300, contains=["other_meat"])


def no_estimate_records(dishes):
    return {d.id: {"method": "hybrid_rag", "candidates": [], "caveat": "", "estimate": None, "reason": "no candidate"} for d in dishes}


def test_chain_researcher_ok():
    dishes = dishes_from([("Moo Goo Gai Pan", 14.0)])
    recs = no_estimate_records(dishes)
    s = fill_missing(dishes, recs, llm_answering(research=lambda _: MGGP, rough=fail), Trace())
    assert recs["d1"]["method"] == "researched" and recs["d1"]["estimate"]["confidence"] == "medium"
    assert recs["d1"]["estimate"]["sources"]
    assert s["researched"] == 1 and s["rough"] == 0 and s["llm_calls"] == 1


def test_chain_researcher_fails_then_rough_estimate():
    dishes = dishes_from([("Peking Duck", 40.0)])
    recs = no_estimate_records(dishes)
    s = fill_missing(dishes, recs, llm_answering(research=fail, rough=lambda p: RoughEstimates(estimates=[ROUGH_DUCK])), Trace())
    est = recs["d1"]["estimate"]
    assert recs["d1"]["method"] == "llm_estimate" and est["confidence"] == "low"
    assert est["full_serving"]["kcal"] == {"low": 600, "typical": 800, "high": 1000}
    assert not est["vegetarian"]
    assert recs["d1"]["fallback_trail"][0].startswith("researcher: RuntimeError")
    assert s["rough"] == 1 and s["llm_calls"] == 1  # the failed research call recorded no tokens


def test_chain_everything_fails_leaves_the_dish_out():
    dishes = dishes_from([("Peking Duck", 40.0)])
    recs = no_estimate_records(dishes)
    s = fill_missing(dishes, recs, llm_answering(research=fail, rough=fail), Trace())
    assert recs["d1"]["estimate"] is None and s["unestimated"] == 1
    assert recs["d1"]["reason"] == "no candidate"  # the knowledge-base reason is kept


def test_rough_estimate_out_of_range_is_rejected():
    bad = ROUGH_DUCK.model_copy(update={"kcal_low": 900, "kcal_typical": 800})
    dishes = dishes_from([("Peking Duck", 40.0)])
    recs = no_estimate_records(dishes)
    fill_missing(dishes, recs, llm_answering(research=fail, rough=lambda p: RoughEstimates(estimates=[bad])), Trace())
    assert recs["d1"]["estimate"] is None


def test_slow_researcher_times_out_and_falls_through(monkeypatch):
    monkeypatch.setattr(researcher, "TIMEOUT_SECONDS", 0.2)

    def slow(_):
        time.sleep(2)
        return MGGP
    dishes = dishes_from([("Peking Duck", 40.0)])
    recs = no_estimate_records(dishes)
    start = time.perf_counter()
    fill_missing(dishes, recs, llm_answering(research=slow, rough=lambda p: RoughEstimates(estimates=[ROUGH_DUCK])), Trace())
    assert time.perf_counter() - start < 1.5
    assert recs["d1"]["fallback_trail"][0] == "researcher: timed out" and recs["d1"]["method"] == "llm_estimate"


def test_kb_hits_never_call_the_fallback():
    dishes = dishes_from([("Beef with Broccoli", 16.0)])
    recs = {"d1": {"method": "kb_exact_alias", "estimate": {"kb_id": "beef_and_broccoli"}}}
    s = fill_missing(dishes, recs, llm_answering(research=fail, rough=fail), Trace())
    assert s == {"attempted": 0, "researched": 0, "rough": 0, "unestimated": 0, "cache_hits": 0}


# --- end to end ------------------------------------------------------------------------------------


def test_pipeline_uses_the_fallback_and_reports_its_cost(embedder):
    dishes = dishes_from([("蘑菇鸡片", "Moo Goo Gai Pan", 14.5), ("Steamed Rice", 2.0)])
    r = run(make_fake_llm(embedder), embedder, Goals(max_kcal=900, min_protein_g=30), mode="C", dishes=dishes)
    est = {e["name_en"]: e for e in r["estimates"]}
    assert est["Moo Goo Gai Pan"]["method"] == "researched" and est["Moo Goo Gai Pan"]["sources"]
    assert r["fallback"]["researched"] == 1 and "tokens" in r["fallback"]
    assert "research" in r["trace"]["by_stage"] and "fallback" in r["trace"]["stage_seconds"]
    assert any(i["name_en"] == "Moo Goo Gai Pan" for i in r["recommendation"]["items"])


def test_pipeline_fallback_off_keeps_the_old_behaviour(embedder):
    dishes = dishes_from([("蘑菇鸡片", "Moo Goo Gai Pan", 14.5), ("Steamed Rice", 2.0)])
    r = run(make_fake_llm(embedder), embedder, Goals(max_kcal=900), mode="C", dishes=dishes, fallback=False)
    assert "fallback" not in r
    assert not next(e for e in r["estimates"] if e["name_en"] == "Moo Goo Gai Pan").get("full_serving")


def test_vegetarian_preference_excludes_a_rough_lamb_estimate(embedder):
    llm = make_fake_llm(embedder)
    dishes = dishes_from([("孜然羊肉", "Cumin Lamb", 22.0), ("Steamed Rice", 2.0)])
    r = run(llm, embedder, Goals(preferences=["vegetarian"]), mode="C", dishes=dishes)
    assert next(e for e in r["estimates"] if e["name_en"] == "Cumin Lamb")["method"] == "llm_estimate"
    assert "Cumin Lamb" in [x["name"] for x in r["optimizer"]["excluded"]]


def test_moo_goo_gai_pan_is_researched_with_the_grown_snapshot():
    est = to_estimate(MGGP, "regular")
    assert "Left out" not in " ".join(est["full_serving"]["assumptions"])


# --- a rough estimate caps the status at "Likely meets" ----------------------------------------------


def test_rough_estimate_caps_meets_at_likely_end_to_end(embedder):
    # Every goal holds even at the cautious end, but Cumin Lamb is only an LLM guess (confidence low).
    dishes = dishes_from([("孜然羊肉", "Cumin Lamb", 22.0), ("Steamed Rice", 2.0)])
    r = run(make_fake_llm(embedder), embedder, Goals(max_kcal=1200, min_protein_g=25), mode="C", dishes=dishes)
    opt = r["optimizer"]["options"][0]
    assert [i["name_en"] for i in opt["items"]][0] == "Cumin Lamb"
    assert {k: v["status"] for k, v in opt["goal_status"].items() if k != "budget"} == {"max_kcal": "meets", "min_protein_g": "meets"}
    assert opt["order_status"] == "likely" and opt["capped_by_confidence"]
    assert opt["order_label"] == "Likely meets (rough estimate for Cumin Lamb)"
    assert r["recommendation"]["order_status"] == "likely"
    assert r["critic"]["passed"] and not r["critic"]["fallback_used"], r["critic"]
