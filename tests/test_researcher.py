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


# --- 1/2. rough estimate: one retry on a temporary error, real error text in the trail ---------------


class InternalServerError(Exception):  # named like litellm's; is_transient also reads status_code
    status_code = 500


class RateLimitError(Exception):
    status_code = 429


def rough_llm(errors: list, log: list):
    """The rough-estimate call raises errors[0], errors[1], ... in turn, then answers."""
    def rough(_):
        log.append("rough")
        if errors:
            raise errors.pop(0)
        return RoughEstimates(estimates=[ROUGH_DUCK])
    return llm_answering(research=fail, rough=rough)


@pytest.mark.parametrize("error", [InternalServerError("Internal error encountered."), RateLimitError("quota exceeded")])
def test_rough_estimate_retries_once_on_a_temporary_error(error):
    log, dishes = [], dishes_from([("Peking Duck", 40.0)])
    recs = no_estimate_records(dishes)
    s = fill_missing(dishes, recs, rough_llm([error], log), Trace())
    assert log == ["rough", "rough"] and recs["d1"]["method"] == "llm_estimate" and s["rough"] == 1
    assert recs["d1"]["fallback_trail"][-1] == "rough estimate: ok"


def test_rough_estimate_retries_only_once_and_keeps_the_error_text():
    log, dishes = [], dishes_from([("Peking Duck", 40.0)])
    recs = no_estimate_records(dishes)
    fill_missing(dishes, recs, rough_llm([InternalServerError("Internal error encountered."),
                                          InternalServerError("Internal error, again.")], log), Trace())
    assert log == ["rough", "rough"] and recs["d1"]["estimate"] is None
    assert recs["d1"]["fallback_trail"][-1] == "rough estimate: Internal error, again."


def test_rough_estimate_does_not_retry_other_errors():
    log, dishes = [], dishes_from([("Peking Duck", 40.0)])
    recs = no_estimate_records(dishes)
    fill_missing(dishes, recs, rough_llm([ValueError("bad request: schema rejected")], log), Trace())
    assert log == ["rough"] and recs["d1"]["fallback_trail"][-1] == "rough estimate: bad request: schema rejected"


def test_rough_estimate_retry_needs_time_left_and_gets_only_what_is_left(monkeypatch):
    from menusnap import fallback
    seen = []

    class Spy(FakeLLM):
        def chat(self, trace, stage, messages, response_format=None, tools=None, tool_choice=None, timeout=None):
            if stage == "rough_estimate":
                seen.append(timeout)
            return super().chat(trace, stage, messages, response_format, tools, tool_choice, timeout)

    def make(errors):
        def handler(stage, messages, rf, tools):
            if stage == "research":
                raise RuntimeError("boom")
            if errors:
                time.sleep(0.05)  # the failed call uses some of the 8 s
                raise errors.pop(0)
            return RoughEstimates(estimates=[ROUGH_DUCK])
        return Spy(handler)

    dishes = dishes_from([("Peking Duck", 40.0)])
    fill_missing(dishes, no_estimate_records(dishes), make([InternalServerError("x")]), Trace())
    assert seen[0] == 8.0 and 7.0 < seen[1] < 7.99  # the retry gets what is left of the 8 s
    seen.clear()
    monkeypatch.setattr(fallback, "ROUGH_TIMEOUT_SECONDS", 0.5)  # less than MIN_RETRY_SECONDS left: no retry
    recs = no_estimate_records(dishes)
    fill_missing(dishes, recs, make([InternalServerError("x")]), Trace())
    assert seen == [0.5] and recs["d1"]["estimate"] is None


def test_is_transient_looks_through_llm_error():
    from menusnap.llm import LLMError, is_transient
    try:
        try:
            raise InternalServerError("500")
        except InternalServerError as inner:
            raise LLMError("rough_estimate: model call failed") from inner
    except LLMError as e:
        assert is_transient(e)
    assert not is_transient(LLMError("rough_estimate: model did not return valid RoughEstimates"))
    assert not is_transient(ValueError("400"))


# --- 3. an ingredient name that ends with exactly one snapshot food -----------------------------------


@pytest.mark.parametrize("name, food", [
    ("whole duck", "duck"), ("roasted whole duck", "duck"), ("fresh snow peas", "snow peas"),
    ("canned water chestnut", "water chestnuts"), ("boneless skinless chicken breast", "chicken breast"),
    ("lean ground beef", None),        # "ground beef" and "beef": more than one food fits
    ("homemade beef broth", None),     # "beef broth" and "beef"
    ("egg noodles", None),             # egg is not the last word: egg noodles are not egg
    ("potato starch", None), ("jellyfish", None),
])
def test_contained_food(name, food):
    assert researcher._contained_food(name) == food


def test_whole_duck_is_totalled_as_duck_and_chicken_broth_never_as_chicken():
    est = to_estimate(recipe(("whole duck", 250), ("chicken broth", 50), ("scallion", 20)), "regular")
    want = kcal("duck", 250) + kcal("chicken broth", 50) + kcal("scallion", 20)
    assert est["full_serving"]["kcal"]["typical"] == pytest.approx(want)
    assert "Left out" not in " ".join(est["full_serving"]["assumptions"])
    assert researcher._lookup(ing("chicken broth", 50))[1] == "chicken broth"


# --- 4. the "Not recommended" note names every step that failed ---------------------------------------


def test_not_recommended_note_names_the_researcher_and_rough_estimate_failures():
    from menusnap.optimize import optimize
    dishes = dishes_from([("Peking Duck", 40.0), ("Steamed Rice", 2.0)])
    recs = no_estimate_records(dishes[:1])
    recs["d1"]["reason"] = "matcher: no candidate is the same dish"
    duck = recipe(("duck", 250), ("mandarin pancakes", 80), ("scallion", 20), ("cucumber", 30))  # pancakes: 21%

    def server_error(_):
        raise InternalServerError("Internal error encountered.")
    fill_missing(dishes[:1], recs, llm_answering(research=lambda _: duck, rough=server_error), Trace())
    reason = next(x["reason"] for x in optimize(dishes[:1], recs, Goals(max_kcal=800))["excluded"])
    assert reason == ("No nutrition estimate. Knowledge base: matcher: no candidate is the same dish; "
                      "researcher: 21% of the order has no USDA snapshot entry (mandarin pancakes 80 g); "
                      "rough estimate: Internal error encountered.")


def test_not_recommended_note_without_fallback_is_unchanged():
    from menusnap.optimize import optimize
    dishes = dishes_from([("Peking Duck", 40.0)])
    recs = no_estimate_records(dishes)
    reason = optimize(dishes, recs, Goals(max_kcal=800))["excluded"][0]["reason"]
    assert reason == "No nutrition estimate (no candidate)."


# --- 6. cold start: background warm-up, 15 s for the process's first researcher call ------------------


def test_first_researcher_call_gets_15s_then_8s():
    seen = []

    class Spy(FakeLLM):
        def chat(self, trace, stage, messages, response_format=None, tools=None, tool_choice=None, timeout=None):
            seen.append(timeout)
            return super().chat(trace, stage, messages, response_format, tools, tool_choice, timeout)

    researcher.reset_first_call(False)
    calls = iter([RuntimeError("cold start failure"), MGGP])

    def handler(*_):
        out = next(calls)
        if isinstance(out, Exception):
            raise out
        return out
    with pytest.raises(ResearchError):  # the first call finishing, even with an error, ends the cold start
        researcher.research(Spy(handler), Trace(), "Moo Goo Gai Pan", "")
    researcher.research(Spy(handler), Trace(), "Moo Goo Gai Pan", "")
    assert seen == [15.0, 8.0]


def test_fallback_waits_for_the_longer_first_call(monkeypatch):
    monkeypatch.setattr(researcher, "FIRST_CALL_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(researcher, "TIMEOUT_SECONDS", 0.1)
    researcher.reset_first_call(False)

    def slowish(_):
        time.sleep(0.5)  # over the warm 0.1 s (+1 s wait slack is not enough to matter here) but under the cold 1 s
        return MGGP
    dishes = dishes_from([("Moo Goo Gai Pan", 14.0)])
    recs = no_estimate_records(dishes)
    fill_missing(dishes, recs, llm_answering(research=slowish, rough=fail), Trace())
    assert recs["d1"]["method"] == "researched"


def test_warm_up_ignores_errors_and_caches_a_success():
    researcher.warm_up(llm_answering(research=fail))  # no exception
    log = []
    researcher.warm_up(llm_answering(research=lambda _: MGGP, log=log))
    _, _, cached = researcher.research(llm_answering(research=fail), Trace(), *researcher.WARMUP_DISH)
    assert cached and len(log) == 1


def test_app_startup_fires_one_background_warm_up(monkeypatch):
    import threading

    from fastapi.testclient import TestClient

    import app as web
    started = threading.Event()
    monkeypatch.setenv("MENUSNAP_WARMUP", "1")
    monkeypatch.setattr(researcher, "warm_up", lambda llm: (time.sleep(0.3), started.set()))
    t0 = time.perf_counter()
    with TestClient(web.app) as client:  # runs the lifespan (startup)
        assert time.perf_counter() - t0 < 0.3  # startup did not wait for the warm-up call
        assert client.get("/api/health").json()["ok"]
        assert started.wait(2)
