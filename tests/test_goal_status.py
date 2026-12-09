"""Goal status (meets / likely / fails per goal and overall), strictness settings, ranking, the
all-fails -> infeasible case, and the one-change "close the gap" line (only when an order fails)."""

import json
import math
from itertools import combinations, product

import pytest

from conftest import ROOT, dishes_from
from eval.checks import scenario_dishes, scenario_fallback, scenario_goals
from eval.fakes import make_fake_llm
from menusnap import optimize as opt_mod
from menusnap.estimate import match_and_estimate
from menusnap.llm import Trace
from menusnap.optimize import _item, evaluate, gap_suggestion, goal_status, optimize, typical_margin
from menusnap.pipeline import run
from menusnap.schemas import Goals
from menusnap.verify import verify_goal_extras

STRICT = {"max_kcal": "strict", "min_protein_g": "strict"}
TYPICAL = {"max_kcal": "typical", "min_protein_g": "typical"}


def totals(kcal, protein):
    return {"kcal": dict(zip(("low", "typical", "high"), kcal)), "protein_g": dict(zip(("low", "typical", "high"), protein))}


# The bilingual eval menu (eval/images/menu_bilingual.png; the demo photo before the 24-dish one).
DEMO = [("酸辣汤", "Hot & Sour Soup", 5.5), ("宫保鸡丁", "Kung Pao Chicken", 15.95), ("西兰花牛肉", "Beef with Broccoli", 16.95),
        ("麻婆豆腐", "Mapo Tofu", 12.95), ("椒盐虾", "Salt & Pepper Shrimp", 19.95), ("蒜蓉小白菜", "Garlic Bok Choy", 11.95),
        ("蛋炒饭", "Egg Fried Rice", 10.95), ("白饭", "Steamed Rice", 2.0)]


@pytest.fixture
def demo(fake_llm, embedder):
    dishes = dishes_from(DEMO)
    return dishes, match_and_estimate(dishes, fake_llm, embedder, Trace())


# --- per-goal status --------------------------------------------------------------------------------


@pytest.mark.parametrize("protein, status", [
    ((36, 41, 50), "meets"),    # typical and low pass
    ((35, 41, 50), "meets"),    # boundary: low == goal
    ((33, 42, 51), "likely"),   # the demo case: typical passes, low does not
    ((20, 35, 40), "likely"),   # boundary: typical == goal
    ((20, 34, 50), "fails"),    # typical fails (even though the high end would pass)
])
def test_protein_status_default_is_typical(protein, status):
    s = goal_status(totals((300, 400, 500), protein), Goals(min_protein_g=35))["min_protein_g"]
    assert s["status"] == status and s["strictness"] == "typical"


@pytest.mark.parametrize("kcal, estimate_status, status", [
    ((300, 450, 600), "meets", "meets"),
    ((300, 450, 700), "meets", "meets"),    # boundary: high == cap
    ((300, 550, 800), "likely", "fails"),   # typical under the cap, high over it: strict -> fails
    ((300, 700, 900), "likely", "fails"),   # boundary: typical == cap
    ((500, 750, 950), "fails", "fails"),    # typical over the cap
])
def test_kcal_status_default_is_strict(kcal, estimate_status, status):
    s = goal_status(totals(kcal, (10, 20, 30)), Goals(max_kcal=700))["max_kcal"]
    assert (s["estimate_status"], s["status"], s["strictness"]) == (estimate_status, status, "strict")


def test_strictness_settings_change_only_likely():
    t, g = totals((300, 550, 800), (33, 42, 51)), Goals(max_kcal=700, min_protein_g=35)
    assert {k: v["status"] for k, v in goal_status(t, g, STRICT).items()} == {"max_kcal": "fails", "min_protein_g": "fails"}
    assert {k: v["status"] for k, v in goal_status(t, g, TYPICAL).items()} == {"max_kcal": "likely", "min_protein_g": "likely"}
    # meets and fails do not depend on strictness
    for cfg in (STRICT, TYPICAL):
        assert goal_status(totals((300, 400, 500), (40, 45, 50)), g, cfg)["min_protein_g"]["status"] == "meets"
        assert goal_status(totals((800, 900, 950), (10, 20, 30)), g, cfg)["max_kcal"]["status"] == "fails"


def test_per_goal_fields_and_cautious_gap():
    s = goal_status(totals((386, 570, 787), (33, 42, 51)), Goals(max_kcal=800, min_protein_g=35))
    p, k = s["min_protein_g"], s["max_kcal"]
    assert (p["status"], p["typical"], p["low"], p["high"], p["goal"]) == ("likely", 42, 33, 51, 35)
    assert p["cautious_gap"] == 2 and p["cautious_text"] == "could dip to 33 g, goal 35 g"
    assert p["text"] == "Could dip to 33 g (goal 35 g)"
    assert k["status"] == "meets" and k["cautious_text"] is None and k["cautious_gap"] == 0
    over = goal_status(totals((300, 550, 850), (1, 2, 3)), Goals(max_kcal=800))["max_kcal"]
    assert over["cautious_text"] == "could reach 850 kcal, cap 800 kcal" and over["cautious_gap"] == 50
    assert over["text"] == "Could reach 850 kcal, over the 800 kcal cap"


def test_no_goals_no_status():
    assert goal_status(totals((1, 2, 3), (1, 2, 3)), Goals()) == {}


# --- order status -----------------------------------------------------------------------------------


def _ev(demo, picks, goals):
    dishes, recs = demo
    by = {d.name_en: d for d in dishes}
    return evaluate([_item(by[n], recs[by[n].id]["estimate"], p) for n, p in picks], goals)


def test_order_status_is_the_worst_goal(demo):
    shrimp_rice = [("Salt & Pepper Shrimp", 1.0), ("Steamed Rice", 0.5)]  # 386/570/787 kcal, 33/42/51 g
    ev = _ev(demo, shrimp_rice, Goals(max_kcal=800, min_protein_g=35))
    assert ev["order_status"] == "likely" and ev["feasible"] and ev["unmet"] == []
    assert ev["order_label"] == "Likely meets (protein could dip to 33 g)"
    assert ev["checks"] == {"kcal_cap": "pass", "protein_goal": "likely", "budget": "n/a"}
    assert _ev(demo, shrimp_rice, Goals(max_kcal=900, min_protein_g=30))["order_label"] == "Meets your goals"
    fails = _ev(demo, shrimp_rice, Goals(max_kcal=800, min_protein_g=80))
    assert fails["order_status"] == "fails" and fails["order_label"] == "Doesn't meet" and fails["unmet"] == ["min_protein_g"]
    # a budget over the limit fails the order; an unconfirmed one (missing price) does not
    assert _ev(demo, shrimp_rice, Goals(max_kcal=900, min_protein_g=30, budget=10))["order_status"] == "fails"


def test_unconfirmed_budget_does_not_lower_status(fake_llm, embedder):
    dishes = dishes_from([("Salt and Pepper Shrimp", None)])
    recs = match_and_estimate(dishes, fake_llm, embedder, Trace())
    ev = evaluate([_item(dishes[0], recs["d1"]["estimate"], 1.0)], Goals(max_kcal=900, min_protein_g=30, budget=30))
    assert ev["checks"]["budget"] == "unconfirmed" and ev["order_status"] == "meets"
    assert ev["goal_status"]["budget"]["status"] == "unconfirmed"


# --- optimizer: acceptable status, ranking, infeasible ---------------------------------------------


def test_demo_case_is_likely_not_infeasible(demo):
    dishes, recs = demo
    res = optimize(dishes, recs, Goals(max_kcal=800, min_protein_g=35, preferences=["no pork"]))
    top = res["options"][0]
    assert res["status"] == "feasible"
    # Shrimp alone ($19.95) beats shrimp + half rice ($21.95): the rice adds 3 g protein, under 10% of the goal.
    assert [(i["portion_label"], i["name_en"]) for i in top["items"]] == [("full", "Salt & Pepper Shrimp")]
    assert top["order_status"] == "likely" and top["totals"]["protein_g"] == {"low": 31, "typical": 39, "high": 47}
    assert all(o["order_status"] == "likely" for o in res["options"])  # nothing meets both at the cautious end


def test_strict_kcal_cap_never_accepts_likely(demo):
    dishes, recs = demo
    # Kung pao alone: 659 typical, 996 high. Typical is under 700 but the cap is strict.
    res = optimize(dishes, recs, Goals(max_kcal=700, min_protein_g=38))
    for o in res["options"]:
        if res["status"] == "feasible":
            assert o["totals"]["kcal"]["high"] <= 700 and o["totals"]["protein_g"]["typical"] >= 38


def test_strict_protein_config_restores_the_old_rule(demo, monkeypatch):
    dishes, recs = demo
    monkeypatch.setitem(opt_mod.GOAL_STRICTNESS, "min_protein_g", "strict")
    res = optimize(dishes, recs, Goals(max_kcal=800, min_protein_g=35, preferences=["no pork"]))
    assert res["status"] == "infeasible" and res["options"][0]["order_status"] == "fails"
    assert res["options"][0]["unmet"] == ["min_protein_g"]


def test_ranking_status_first_then_margin(demo):
    dishes, recs = demo
    goals = Goals(max_kcal=1100, min_protein_g=42)
    o = optimize(dishes, recs, goals, top_k=100)["options"]
    # option 1 meets; "likely" options with a larger typical margin still rank below it
    assert o[0]["order_status"] == "meets" and o[1]["order_status"] == "likely"
    assert max(typical_margin(x["totals"], goals) for x in o[1:]) > typical_margin(o[0]["totals"], goals)
    ranks = [opt_mod.STATUS_RANK[x["order_status"]] for x in o]
    assert ranks == sorted(ranks, reverse=True)


def _brute_totals(recs, combo, portions):
    out = {}
    for key in ("kcal", "protein_g"):
        v = {k: sum(recs[d.id]["estimate"]["full_serving"][key][k] * p for d, p in zip(combo, portions)) for k in ("low", "typical", "high")}
        out[key] = {"low": math.floor(v["low"] + 1e-9), "typical": round(v["typical"]), "high": math.ceil(v["high"] - 1e-9)}
    return out


def test_option_1_matches_independent_brute_force(demo):
    """Option 1 = best status (protein typical, kcal strict), then the largest min-margin, of any order."""
    dishes, recs = demo
    goals = Goals(max_kcal=900, min_protein_g=35, budget=40)
    res = optimize(dishes, recs, goals)
    best = None
    for k in (1, 2, 3):
        for combo in combinations(dishes, k):
            for portions in product((0.5, 1.0), repeat=k):
                t = _brute_totals(recs, combo, portions)
                if t["kcal"]["high"] > 900 or t["protein_g"]["typical"] < 35 or sum(d.price for d in combo) > 40:
                    continue
                status = 2 if t["protein_g"]["low"] >= 35 else 1
                margin = round(min((900 - t["kcal"]["typical"]) / 900, (t["protein_g"]["typical"] - 35) / 35), 3)
                best = max(best or (0, 0), (status, margin))
    top = res["options"][0]
    assert (opt_mod.STATUS_RANK[top["order_status"]], round(typical_margin(top["totals"], goals), 3)) == best


def test_all_fails_is_infeasible(demo):
    dishes, recs = demo
    res = optimize(dishes, recs, Goals(max_kcal=800, min_protein_g=80, preferences=["no pork"]))
    assert res["status"] == "infeasible"
    assert res["options"] and all(o["order_status"] == "fails" and "min_protein_g" in o["unmet"] for o in res["options"])
    # 80 g is reachable on its own (with far more than 800 kcal), just not under the cap
    assert res["diagnostics"]["why_infeasible"] == ["Each goal can be met on its own, but not all of them in the same order."]
    unreachable = optimize(dishes, recs, Goals(min_protein_g=150, preferences=["no pork"]))
    assert unreachable["status"] == "infeasible"
    assert unreachable["diagnostics"]["why_infeasible"][0].startswith("No order of up to 3 dishes reaches 150 g protein (typical estimate)")


# --- pipeline: the three demo outcomes, and the labels always agree with the checks ---------------


@pytest.mark.parametrize("goals, status, label", [
    (dict(max_kcal=800, min_protein_g=35), "likely", "Likely meets (protein could dip to 31 g)"),
    (dict(max_kcal=900, min_protein_g=30), "meets", "Meets your goals"),
    (dict(max_kcal=800, min_protein_g=80), "fails", "Doesn't meet"),
])
def test_pipeline_demo_outcomes(embedder, goals, status, label):
    r = run(make_fake_llm(embedder), embedder, Goals(**goals, preferences=["no pork"]), mode="C", dishes=dishes_from(DEMO))
    rec = r["recommendation"]
    assert (rec["order_status"], rec["order_label"]) == (status, label)
    assert rec["claims"]["overall"] == status and r["critic"]["passed"]
    assert (rec["gap_suggestion"] is not None) == (status == "fails")  # "Closing the gap" only when it fails
    assert len([s for s in rec["explanation"].split(". ") if s]) <= 2


def test_statuses_agree_with_checks_in_every_scenario(embedder):
    scenarios = json.loads((ROOT / "eval" / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    seen = set()
    for s in scenarios:
        r = run(make_fake_llm(embedder), embedder, scenario_goals(s), mode="C", dishes=scenario_dishes(s),
                fallback=scenario_fallback(s))
        rec = r["recommendation"]
        as_check = {"meets": "pass", "likely": "likely", "fails": "fail"}
        for goal, check in (("max_kcal", "kcal_cap"), ("min_protein_g", "protein_goal")):
            if goal in rec["goal_status"]:
                seen.add(rec["goal_status"][goal]["status"])
                assert as_check[rec["goal_status"][goal]["status"]] == rec["checks"][check], (s["id"], goal)
        assert (rec["order_status"] == "fails") == bool(rec["unmet"]), s["id"]
        assert r["critic"]["passed"], s["id"]
    assert {"meets", "likely"} <= seen


# --- closing the gap (only when the order fails) ----------------------------------------------------

# The English menu photo (eval/images/menu_english.png). Solo meals combine at most 2 dishes; the
# closest order for 64 g is full Pho Bo + full Pad Thai: 45/56/67 g, typical 56 < 64 -> fails. A full
# edamame makes it 54/68/84 g (likely); miso soup or half edamame adds fewer kcal but stays short.
GAP_MENU = [("Pho Bo", 13.95), ("Pad Thai", 14.95), ("Beef Chow Fun", 15.5), ("Fried Spring Rolls (3)", 6.95),
            ("Edamame", 5.0), ("Miso Soup", 3.5)]
GAP_GOALS = dict(max_kcal=1800, min_protein_g=64, meal_style="solo")


def test_gap_suggestion_found(embedder):
    r = run(make_fake_llm(embedder), embedder, Goals(**GAP_GOALS), mode="C", dishes=dishes_from(GAP_MENU))
    rec = r["recommendation"]
    assert [(i["portion_label"], i["name_en"]) for i in rec["items"]] == [("full", "Pho Bo"), ("full", "Pad Thai")]
    assert rec["order_status"] == "fails" and rec["totals"]["protein_g"] == {"low": 45, "typical": 56, "high": 67}
    gap = rec["gap_suggestion"]
    assert gap["found"] and gap["action"] == "add" and gap["portion"] == "full" and gap["added_cost"] == 5.0
    assert gap["new_status"] == "likely"
    menu = {d["id"]: d for d in r["menu"]["dishes"]}
    assert menu[gap["dish_id"]]["name_en"] == "Edamame"
    assert gap["text"] == ("Add a full order of Edamame (+$5.00) to reach 64 g protein: the order would then likely meet "
                           "your goals under the current estimates, about 927–1639 kcal and 54–84 g protein in total, "
                           "$33.90 altogether. That is 3 dishes, more than the 2 normally combined for this meal style.")
    assert "guarantee" not in gap["text"]
    check = next(c for c in r["critic"]["checks"] if c["name"] == "gap_suggestion_verified")
    assert check["passed"] and r["critic"]["passed"]


def test_no_gap_line_when_likely_or_meets(embedder):
    for protein in (50, 30):  # 50: likely (56 g typical, 45 g low); 30: meets
        r = run(make_fake_llm(embedder), embedder, Goals(**{**GAP_GOALS, "min_protein_g": protein}), mode="C",
                dishes=dishes_from(GAP_MENU))
        assert r["recommendation"]["order_status"] in ("likely", "meets")
        assert r["recommendation"]["gap_suggestion"] is None


def test_no_gap_suggestion_when_nothing_works(embedder):
    r = run(make_fake_llm(embedder), embedder, Goals(**{**GAP_GOALS, "min_protein_g": 75}), mode="C", dishes=dishes_from(GAP_MENU))
    gap = r["recommendation"]["gap_suggestion"]
    assert gap["found"] is False and gap["text"].startswith("No single change on this menu") and "75 g protein" in gap["text"]
    assert r["critic"]["passed"]


def test_gap_suggestion_respects_avoid_preferences(embedder):
    goals = Goals(**{**GAP_GOALS, "preferences": ["no soy"]})
    dishes = dishes_from(GAP_MENU)
    recs = match_and_estimate(dishes, make_fake_llm(embedder), embedder, Trace())
    by_name = {d.name_en: d for d in dishes}
    assert "soy" in recs[by_name["Edamame"].id]["estimate"]["contains"]
    items = [_item(by_name[n], recs[by_name[n].id]["estimate"], 1.0) for n in ("Pho Bo", "Pad Thai")]
    gap = gap_suggestion(items, dishes, recs, goals)
    assert gap is not None and (not gap["found"] or gap["dish_id"] != by_name["Edamame"].id)


# --- rounding never makes a goal pass -------------------------------------------------------------


def test_totals_round_outward_from_unrounded_values(fake_llm, embedder):
    """Shrimp 31.2 + edamame 9.5 + rice 4.0 = 44.7 g protein (low). Summing per-item values rounded to
    the nearest gram (31 + 10 + 4) gave 45 and passed a 45 g cautious check; the total must be 44."""
    dishes = dishes_from([("Salt and Pepper Shrimp", 19.95), ("Edamame", 5.0), ("Steamed Rice", 2.0)])
    recs = match_and_estimate(dishes, fake_llm, embedder, Trace())
    items = [_item(d, recs[d.id]["estimate"], 1.0) for d in dishes]
    assert 44 < sum(i["raw"]["protein_g"]["low"] for i in items) < 45
    assert sum(i["protein_g"]["low"] for i in items) == 45  # the old, wrong way
    ev = evaluate(items, Goals(min_protein_g=45))
    assert ev["totals"]["protein_g"]["low"] == 44
    assert ev["goal_status"]["min_protein_g"]["estimate_status"] == "likely"  # the cautious end fails at 44 g
    assert evaluate(items, Goals(min_protein_g=45), STRICT)["checks"]["protein_goal"] == "fail"
    raw_high = sum(i["raw"]["kcal"]["high"] for i in items)
    assert ev["totals"]["kcal"]["high"] == math.ceil(raw_high) >= raw_high


def test_unrounded_sum_still_passes_when_it_really_meets_the_goal(fake_llm, embedder):
    """Grader task 3: half General Tso's (11.85 g) + half congee (0.90 g) = 12.75 g >= 12 g."""
    dishes = dishes_from([("General Tso's Chicken", 15.0), ("Sweet and Sour Pork", 15.0), ("Plain Congee", 5.0)])
    recs = match_and_estimate(dishes, fake_llm, embedder, Trace())
    res = optimize(dishes, recs, Goals(max_kcal=650, min_protein_g=12))
    assert res["status"] == "feasible"
    assert res["options"][0]["totals"]["protein_g"]["low"] >= 12


# --- verify_goal_extras covers the status and the gap line -----------------------------------------


@pytest.fixture
def gap_case(embedder):
    dishes = dishes_from(GAP_MENU)
    recs = match_and_estimate(dishes, make_fake_llm(embedder), embedder, Trace())
    by_name = {d.name_en: d for d in dishes}
    items = [_item(by_name[n], recs[by_name[n].id]["estimate"], 1.0) for n in ("Pho Bo", "Pad Thai")]
    goals = Goals(**GAP_GOALS)
    gap = gap_suggestion(items, dishes, recs, goals)
    ev = evaluate(items, goals)
    status = {"order_status": ev["order_status"], "order_label": ev["order_label"], "goals": ev["goal_status"]}
    return dishes, recs, items, goals, gap, status


def _gap_check(checks):
    return next(c for c in checks if c["name"] == "gap_suggestion_verified")


def test_verify_accepts_the_computed_suggestion(gap_case):
    dishes, recs, items, goals, gap, status = gap_case
    assert all(c["passed"] for c in verify_goal_extras(status, gap, items, dishes, recs, goals))


@pytest.mark.parametrize("tamper", [
    lambda g: g.update(text=g["text"].replace("54–84", "58–84")),                              # a number not computed
    lambda g: g["new_totals"]["protein_g"].update(low=g["new_totals"]["protein_g"]["low"] + 5),  # wrong totals
    lambda g: g.update(added_cost=1.0),                                                         # wrong price
    lambda g: g["new_order"].append({"dish_id": "d99", "portion": "full"}),                    # off-menu dish
    lambda g: g.update(new_order=[o for o in g["new_order"] if o["dish_id"] != "d1"]),           # drops a dish
    lambda g: g.update(new_status="meets"),                                                     # wrong status
    lambda g: g.update(text=g["text"].replace("likely meet", "guarantee")),                     # "guaranteed" for a likely result
])
def test_verify_rejects_a_tampered_suggestion(gap_case, tamper):
    dishes, recs, items, goals, gap, status = gap_case
    bad = json.loads(json.dumps(gap))
    tamper(bad)
    assert not _gap_check(verify_goal_extras(status, bad, items, dishes, recs, goals))["passed"]


def test_verify_rejects_a_gap_line_when_the_order_does_not_fail(gap_case):
    dishes, recs, items, _, gap, _ = gap_case
    goals = Goals(**{**GAP_GOALS, "min_protein_g": 50})  # likely
    ev = evaluate(items, goals)
    status = {"order_status": ev["order_status"], "order_label": ev["order_label"], "goals": ev["goal_status"]}
    assert ev["order_status"] == "likely"
    assert not _gap_check(verify_goal_extras(status, gap, items, dishes, recs, goals))["passed"]


def test_verify_rejects_wrong_status_or_label(gap_case):
    dishes, recs, items, _, _, _ = gap_case
    goals = Goals(**{**GAP_GOALS, "min_protein_g": 50})
    ev = evaluate(items, goals)
    good = {"order_status": ev["order_status"], "order_label": ev["order_label"], "goals": ev["goal_status"]}
    assert ev["order_label"] == "Likely meets (protein could dip to 45 g)"
    assert verify_goal_extras(good, None, items, dishes, recs, goals)[0]["passed"]

    def tampered(fn):
        s = json.loads(json.dumps(good))
        fn(s)
        return verify_goal_extras(s, None, items, dishes, recs, goals)[0]["passed"]

    assert not tampered(lambda s: s["goals"]["min_protein_g"].update(status="meets"))
    assert not tampered(lambda s: s.update(order_status="meets"))
    assert not tampered(lambda s: s.update(order_label="Meets your goals"))
    assert not tampered(lambda s: s["goals"]["min_protein_g"].update(text="Protein goal met (goal 50 g)"))
    assert not tampered(lambda s: s["goals"]["min_protein_g"].update(text="Could dip to 38 g (goal 50 g)"))


def test_no_suggestion_text_uses_only_goal_numbers(gap_case):
    dishes, recs, items, goals, _, status = gap_case
    nothing = {"found": False, "goals": ["min_protein_g"], "text": "No single change on this menu would reach 64 g protein."}
    assert all(c["passed"] for c in verify_goal_extras(status, nothing, items, dishes, recs, goals))
    nothing["text"] = "No single change would reach 64 g protein; you would need 37 g more."
    assert not _gap_check(verify_goal_extras(status, nothing, items, dishes, recs, goals))["passed"]


# --- frontend --------------------------------------------------------------------------------------


def test_frontend_renders_one_status_chip_and_collapsed_details():
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    for s in ('meets: "Meets your goals"', 'likely: "Likely meets"', 'fails: "Doesn\'t meet"',
              "How this was generated", "Other options", "Good to know", 'status === "fails"'):
        assert s in page, s
    assert "goal_states" not in page and "not_guaranteed" not in page
    assert "eat the whole order" not in page and "Estimated full restaurant order" not in page


# --- confidence cap: a low-confidence (rough LLM) estimate caps the order at "Likely meets" -----------


def _est(kcal, protein, confidence):
    return {"kb_id": None, "kb_name": "", "confidence": confidence,
            "full_serving": {"grams": {"low": 250, "typical": 300, "high": 350},
                             "kcal": dict(zip(("low", "typical", "high"), kcal)),
                             "protein_g": dict(zip(("low", "typical", "high"), protein))}}


@pytest.mark.parametrize("confidence, status, capped", [("high", "meets", False), ("medium", "meets", False),
                                                        ("low", "likely", True)])
def test_low_confidence_caps_meets_at_likely(confidence, status, capped):
    (d,) = dishes_from([("X", "Roast Thing", 20.0)])
    ev = evaluate([_item(d, _est((400, 500, 600), (40, 45, 50), confidence), 1)], Goals(max_kcal=800, min_protein_g=30))
    assert {k: v["status"] for k, v in ev["goal_status"].items()} == {"max_kcal": "meets", "min_protein_g": "meets"}
    assert ev["order_status"] == status and ev["capped_by_confidence"] is capped and ev["feasible"]
    assert ev["order_label"] == ("Likely meets (rough estimate for Roast Thing)" if capped else "Meets your goals")


def test_low_confidence_never_upgrades_or_turns_a_strict_goal_into_a_failure():
    (d,) = dishes_from([("X", "Roast Thing", 20.0)])
    # likely stays likely (the rough dish is named alongside the cautious-end note)
    ev = evaluate([_item(d, _est((400, 500, 600), (25, 35, 45), "low"), 1)], Goals(max_kcal=800, min_protein_g=30))
    assert ev["order_status"] == "likely" and not ev["capped_by_confidence"]
    assert ev["order_label"] == "Likely meets (protein could dip to 25 g; rough estimate for Roast Thing)"
    # fails stays fails
    ev = evaluate([_item(d, _est((700, 900, 1100), (40, 45, 50), "low"), 1)], Goals(max_kcal=800))
    assert ev["order_status"] == "fails"
    # the calorie cap itself stays "meets": the cap is on the order, not the strict goal
    ev = evaluate([_item(d, _est((400, 500, 600), (40, 45, 50), "low"), 1)], Goals(max_kcal=800))
    assert ev["goal_status"]["max_kcal"]["status"] == "meets" and ev["order_status"] == "likely"


def test_no_goals_is_not_capped():
    (d,) = dishes_from([("X", "Roast Thing", 20.0)])
    ev = evaluate([_item(d, _est((400, 500, 600), (40, 45, 50), "low"), 1)], Goals())
    assert ev["order_status"] == "meets" and not ev["capped_by_confidence"]


# --- ranking: the cheaper order wins a tie unless the pricier one is clearly better -----------------


def _menu_est(kcal, protein, name):
    e = _est(kcal, protein, "medium")
    e.update(kb_name=name.lower(), kb_name_zh="", course="main", cuisine="", tags=[], contains=[], vegetarian=False)
    return e


def test_cheaper_order_wins_unless_clearly_better_moo_goo_gai_pan():
    # The live result: three halves ($30.90) ranked first, over a full Moo Goo Gai Pan ($14.95) with the
    # same status and almost the same numbers (577 vs 494 kcal, 41 vs 40 g protein).
    dishes = dishes_from([("Moo Goo Gai Pan", 14.95), ("Chicken with Snow Peas", 13.95), ("Steamed Rice", 2.0)])
    ests = [((358, 494, 664), (32, 40, 51)), ((293, 400, 533), (29, 37, 46)), ((195, 260, 325), (4, 5, 7))]
    recs = {d.id: {"estimate": _menu_est(k, p, d.name_en)} for d, (k, p) in zip(dishes, ests)}
    goals = Goals(max_kcal=800, min_protein_g=35)
    ranked = optimize(dishes, recs, goals, top_k=100)["options"]
    names = [sorted((i["portion_label"], i["name_en"]) for i in o["items"]) for o in ranked]
    mggp = names.index([("full", "Moo Goo Gai Pan")])
    halves = names.index([("half", "Chicken with Snow Peas"), ("half", "Moo Goo Gai Pan"), ("half", "Steamed Rice")])
    assert ranked[mggp]["cost"] == 14.95 and ranked[halves]["cost"] == 30.9
    assert ranked[mggp]["order_status"] == ranked[halves]["order_status"] == "likely"
    assert mggp < halves
    # The cheapest likely order wins outright: full Chicken with Snow Peas, $13.95, fewer kcal than Moo Goo Gai Pan.
    assert names[0] == [("full", "Chicken with Snow Peas")]


def test_pricier_order_wins_when_clearly_better():
    # Two dishes, same status: the $20 one has 10 g more protein (over 10% of a 35 g goal) and no more kcal.
    dishes = dishes_from([("Lean Dish", 20.0), ("Cheap Dish", 10.0)])
    ests = [((300, 400, 500), (40, 50, 60)), ((300, 400, 500), (30, 40, 50))]
    recs = {d.id: {"estimate": _menu_est(k, p, d.name_en)} for d, (k, p) in zip(dishes, ests)}
    top = optimize(dishes, recs, Goals(max_kcal=800, min_protein_g=35), top_k=100)["options"]
    singles = [o for o in top if len(o["items"]) == 1 and o["items"][0]["portion"] == 1]
    assert [o["items"][0]["name_en"] for o in singles] == ["Lean Dish", "Cheap Dish"]


def test_more_kcal_headroom_does_not_win_with_less_protein():
    # The pricier order has 120 fewer kcal (over 10% of the cap) but less protein: the cheaper one wins.
    dishes = dishes_from([("Light Dish", 20.0), ("Cheap Dish", 10.0)])
    ests = [((200, 300, 400), (35, 38, 45)), ((300, 420, 550), (36, 40, 46))]
    recs = {d.id: {"estimate": _menu_est(k, p, d.name_en)} for d, (k, p) in zip(dishes, ests)}
    ranked = optimize(dishes, recs, Goals(max_kcal=800, min_protein_g=35), top_k=100)["options"]
    singles = [o["items"][0]["name_en"] for o in ranked if len(o["items"]) == 1 and o["items"][0]["portion"] == 1]
    assert singles.index("Cheap Dish") < singles.index("Light Dish")
