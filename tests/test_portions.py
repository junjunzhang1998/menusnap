"""Portion profiles (Small / Regular / Large): data, scaling, optimizer, verification, API."""

import json

import pytest
from fastapi.testclient import TestClient

import app as web
from conftest import ROOT, dishes_from
from eval.fakes import make_fake_llm
from menusnap.estimate import match_and_estimate
from menusnap.generate import fallback_output, options_payload
from menusnap.kb import (DISH_PORTION_CATEGORY, KB, PORTION_CATEGORIES, PORTION_PROFILES, full_serving_nutrition,
                         portion_factor)
from menusnap.llm import FakeLLM, Trace
from menusnap.optimize import optimize
from menusnap.pipeline import run
from menusnap.schemas import Goals, ParsedDish, ParsedMenu
from menusnap.verify import verify_order

KEYS = ("low", "typical", "high")
FIXED = [d for d, c in DISH_PORTION_CATEGORY.items() if c == "fixed"]
SCALED = [d for d, c in DISH_PORTION_CATEGORY.items() if c != "fixed"]


# --- data ------------------------------------------------------------------------------------------


def test_every_dish_has_exactly_one_known_category():
    raw = (ROOT / "data" / "portion_profiles.json").read_text(encoding="utf-8")
    # json.loads would silently keep the last of two duplicate keys, so count the raw lines too.
    assignment_lines = [line for line in raw.splitlines() if line.strip().startswith('"') and line.strip().split('"')[1] in KB
                        and line.count('"') == 4]
    assert len(assignment_lines) == len(KB) == 41
    assert set(DISH_PORTION_CATEGORY) == set(KB)
    assert set(DISH_PORTION_CATEGORY.values()) <= set(PORTION_CATEGORIES)


def test_three_profiles_with_regular_default():
    assert set(PORTION_PROFILES) == {"small", "regular", "large"}
    assert Goals().portion_profile == "regular"
    with pytest.raises(ValueError):
        portion_factor("kung_pao_chicken", "not_sure")


def test_approved_factors():
    assert portion_factor("kung_pao_chicken", "large") == 2.0 and portion_factor("kung_pao_chicken", "small") == 0.65
    assert portion_factor("chow_mein", "large") == 1.5
    assert all(portion_factor(d, p) == 1.0 for d in FIXED for p in PORTION_PROFILES)
    assert all(portion_factor(d, "regular") == 1.0 for d in KB)


# --- scaling ---------------------------------------------------------------------------------------


def test_regular_reproduces_original_estimates():
    kp = full_serving_nutrition("kung_pao_chicken")  # default profile
    assert kp == full_serving_nutrition("kung_pao_chicken", "regular")
    assert [round(kp["kcal"][k]) for k in KEYS] == [380, 659, 996]  # values before portion profiles existed
    assert [round(kp["protein_g"][k]) for k in KEYS] == [26, 39, 52]
    assert kp["grams"] == {"low": 200, "typical": 300, "high": 400}


@pytest.mark.parametrize("dish", SCALED)
def test_scaling_is_linear_in_order_weight(dish):
    """Same recipe, factor x the grams -> factor x every kcal and protein number."""
    reg = full_serving_nutrition(dish, "regular")
    for profile in ("small", "large"):
        f = portion_factor(dish, profile)
        other = full_serving_nutrition(dish, profile)
        for key in ("kcal", "protein_g"):
            for k in KEYS:
                assert other[key][k] == pytest.approx(reg[key][k] * f, rel=1e-9), (dish, profile, key, k)
    assert full_serving_nutrition(dish, "small")["kcal"]["high"] < reg["kcal"]["high"] < full_serving_nutrition(dish, "large")["kcal"]["high"]


def test_doubling_the_order_doubles_kung_pao():
    reg, large = full_serving_nutrition("kung_pao_chicken"), full_serving_nutrition("kung_pao_chicken", "large")
    assert large["grams"] == {"low": 400, "typical": 600, "high": 800}
    assert large["kcal"]["high"] == pytest.approx(2 * reg["kcal"]["high"])
    assert large["protein_g"]["low"] == pytest.approx(2 * reg["protein_g"]["low"])


@pytest.mark.parametrize("dish", FIXED)
def test_fixed_size_dishes_never_change(dish):
    reg = full_serving_nutrition(dish, "regular")
    for profile in ("small", "large"):
        other = full_serving_nutrition(dish, profile)
        assert other["grams"] == reg["grams"] and other["kcal"] == reg["kcal"] and other["protein_g"] == reg["protein_g"]


def test_usda_reference_attached_only_where_matched():
    refs = full_serving_nutrition("kung_pao_chicken", "large")["portion"]["usda_restaurant_references"]
    assert refs[0]["fdc_id"] == 167676 and refs[0]["order_grams"] == 604
    assert refs[0]["source_url"].startswith("https://fdc.nal.usda.gov/food-details/167676")
    assert full_serving_nutrition("mapo_tofu")["portion"]["usda_restaurant_references"] == []


# --- optimizer, price, verification ---------------------------------------------------------------


def records_for(rows, profile, fake_llm, embedder):
    dishes = dishes_from(rows)
    return dishes, match_and_estimate(dishes, fake_llm, embedder, Trace(), portion_profile=profile)


def test_half_order_halves_nutrition_and_weight_but_not_price(fake_llm, embedder):
    dishes, recs = records_for([("Kung Pao Chicken", 15.95)], "large", fake_llm, embedder)
    res = optimize(dishes, recs, Goals(max_kcal=1000, portion_profile="large"))
    item = res["options"][0]["items"][0]
    assert item["portion"] == 0.5  # a whole Large order (high 1992 kcal) is over the cap
    assert item["order_grams"] == {"low": 400, "high": 800} and item["eaten_grams"] == {"low": 200, "high": 400}
    assert item["kcal"]["high"] == 996  # half of 1992
    assert item["price_charged"] == 15.95 and res["options"][0]["cost"] == 15.95


def test_larger_profile_changes_feasibility(fake_llm, embedder):
    # Kung pao full order, high kcal / low / typical protein: Small 647 / 17 / 25, Regular 996 / 26 / 39,
    # Large 1992 / 52 / 78.
    rows = [("Kung Pao Chicken", 15.0)]
    goals = {"max_kcal": 1100, "min_protein_g": 25}
    reg = optimize(*records_for(rows, "regular", fake_llm, embedder), Goals(**goals))
    large = optimize(*records_for(rows, "large", fake_llm, embedder), Goals(**goals, portion_profile="large"))
    small = optimize(*records_for(rows, "small", fake_llm, embedder), Goals(**goals, portion_profile="small"))
    assert reg["status"] == "feasible" and reg["options"][0]["items"][0]["portion"] == 1.0
    assert large["status"] == "feasible" and large["options"][0]["items"][0]["portion"] == 0.5  # a whole order is over the cap
    # Small: typical 25 g reaches the goal but the low end (17 g) does not -> "likely", still acceptable
    assert small["status"] == "feasible" and small["options"][0]["order_status"] == "likely"
    tiny = optimize(*records_for(rows, "small", fake_llm, embedder), Goals(max_kcal=1100, min_protein_g=30, portion_profile="small"))
    assert tiny["status"] == "infeasible" and "min_protein_g" in tiny["options"][0]["unmet"]  # too little protein


def test_side_dishes_unaffected_in_optimizer(fake_llm, embedder):
    rows = [("Steamed Rice", 2.0), ("Edamame", 5.0)]
    a = optimize(*records_for(rows, "small", fake_llm, embedder), Goals(max_kcal=900, portion_profile="small"))
    b = optimize(*records_for(rows, "large", fake_llm, embedder), Goals(max_kcal=900, portion_profile="large"))
    assert a["options"][0]["totals"] == b["options"][0]["totals"]


def test_verify_uses_the_selected_profile(fake_llm, embedder):
    rows = [("Kung Pao Chicken", 15.0), ("Hot and Sour Soup", 5.0)]
    dishes, reg_recs = records_for(rows, "regular", fake_llm, embedder)
    _, large_recs = records_for(rows, "large", fake_llm, embedder)
    goals = Goals(max_kcal=1200, portion_profile="large")
    opt = optimize(dishes, large_recs, goals)
    payload = options_payload(goals, opt, {})
    out = fallback_output(opt["options"][0], opt["status"], goals)
    assert verify_order(out, dishes, large_recs, goals, payload, opt["options"])["passed"]
    # The same answer checked against Regular estimates no longer matches: totals were computed for Large.
    report = verify_order(out, dishes, reg_recs, goals, payload, None)
    assert not report["passed"]
    assert any(c["name"] == "claimed_totals_match" and not c["passed"] for c in report["checks"])


def test_never_claims_cap_met_when_high_estimate_exceeds_it(embedder):
    # One Large kung pao order: high 1992 kcal. Even half (996) is over a 900 cap.
    r = run(make_fake_llm(embedder), embedder, Goals(max_kcal=900, portion_profile="large"), mode="C",
            dishes=dishes_from([("Kung Pao Chicken", 15.0)]))
    rec = r["recommendation"]
    assert rec["totals"]["kcal"]["high"] > 900
    assert rec["claims"]["kcal_cap"] == "fails" and rec["order_status"] == "fails" and "max_kcal" in rec["unmet"]
    assert r["critic"]["passed"]


# --- API and frontend ------------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch, embedder):
    base = make_fake_llm(embedder)

    def handler(stage, messages, rf, tools):
        if stage == "parse":
            return ParsedMenu(dishes=[ParsedDish(name_original="Kung Pao Chicken", name_en="Kung Pao Chicken", price=15.0)], legible=True)
        return base.handler(stage, messages, rf, tools)

    monkeypatch.setattr(web, "llm", FakeLLM(handler))
    monkeypatch.setattr(web, "embedder", embedder)
    return TestClient(web.app)


def test_api_propagates_portion_profile(client):
    reg = client.post("/api/recommend", data={"menu_text": "Kung Pao Chicken 15.00", "max_kcal": "3000"}).json()
    large = client.post("/api/recommend", data={"menu_text": "Kung Pao Chicken 15.00", "max_kcal": "3000",
                                                "portion_profile": "large"}).json()
    assert reg["goals"]["portion_profile"] == "regular" and large["goals"]["portion_profile"] == "large"
    assert reg["estimates"][0]["full_serving"]["grams"]["high"] == 400
    assert large["estimates"][0]["full_serving"]["grams"]["high"] == 800
    assert large["estimates"][0]["portion"]["factor"] == 2.0
    assert large["recommendation"]["items"][0]["order_grams"]["high"] == 800
    assert large["critic"]["passed"]


def test_api_rejects_unknown_profile(client):
    r = client.post("/api/recommend", data={"menu_text": "Kung Pao Chicken 15.00", "portion_profile": "not_sure"})
    assert r.status_code == 400


def test_frontend_selector_defaults_to_regular(client):
    page = client.get("/").text
    assert '<select id="portion_profile"' in page
    assert '<option value="regular" selected>Regular (200–400 g)</option>' in page
    assert "Small (130–260 g)" in page and "Large (400–800 g)" in page
    assert "not_sure" not in page and "Not sure" not in page
    assert '"portion_profile"' in page  # sent with the request


def test_scenarios_all_use_regular():
    scenarios = json.loads((ROOT / "eval" / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    assert all(s["goals"]["portion_profile"] == "regular" for s in scenarios)
