"""Three-state goal labels (met / not guaranteed / not met) and the one-change "close the gap" line."""

import json
import math

import pytest

from conftest import ROOT, dishes_from
from eval.checks import scenario_dishes, scenario_goals
from eval.fakes import make_fake_llm
from menusnap.estimate import match_and_estimate
from menusnap.llm import Trace
from menusnap.optimize import _item, evaluate, gap_suggestion, goal_states, optimize
from menusnap.pipeline import run
from menusnap.schemas import Goals
from menusnap.verify import verify_goal_extras


def totals(kcal, protein):
    return {"kcal": dict(zip(("low", "typical", "high"), kcal)), "protein_g": dict(zip(("low", "typical", "high"), protein))}


# --- the three states ------------------------------------------------------------------------------


@pytest.mark.parametrize("protein, state", [
    ((36, 41, 50), "met"),              # low >= goal
    ((35, 41, 50), "met"),              # boundary: low == goal
    ((33, 41, 50), "not_guaranteed"),   # the reported case: 33-50 g vs 35 g
    ((20, 28, 35), "not_guaranteed"),   # boundary: high == goal
    ((20, 28, 34), "not_met"),          # even the high estimate misses
])
def test_protein_states(protein, state):
    s = goal_states(totals((300, 400, 500), protein), Goals(min_protein_g=35))["min_protein_g"]
    assert s["state"] == state


def test_protein_not_guaranteed_wording():
    s = goal_states(totals((329, 527, 776), (33, 41, 50)), Goals(min_protein_g=35))["min_protein_g"]
    assert s["text"] == "Protein goal not guaranteed: could be as low as 33 g (goal 35 g); most likely about 41 g"


@pytest.mark.parametrize("kcal, state", [
    ((300, 450, 600), "met"),
    ((300, 450, 700), "met"),             # boundary: high == cap
    ((300, 550, 800), "not_guaranteed"),
    ((700, 800, 900), "not_guaranteed"),  # boundary: low == cap
    ((750, 850, 950), "not_met"),         # even the low estimate is over
])
def test_kcal_states(kcal, state):
    assert goal_states(totals(kcal, (10, 20, 30)), Goals(max_kcal=700))["max_kcal"]["state"] == state


def test_kcal_not_guaranteed_wording():
    s = goal_states(totals((300, 550, 800), (10, 20, 30)), Goals(max_kcal=700))["max_kcal"]
    assert s["text"] == "Calorie cap not guaranteed: could be as high as 800 kcal (cap 700 kcal); most likely about 550 kcal"


def test_no_goals_no_states():
    assert goal_states(totals((1, 2, 3), (1, 2, 3)), Goals()) == {}


def test_states_agree_with_the_conservative_checks(embedder):
    """'met' is exactly the optimizer/verify pass; the other two are both a fail. The rule is unchanged."""
    scenarios = json.loads((ROOT / "eval" / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    seen = set()
    for s in scenarios:
        r = run(make_fake_llm(embedder), embedder, scenario_goals(s), mode="C", dishes=scenario_dishes(s))
        rec = r["recommendation"]
        for goal, check in (("max_kcal", "kcal_cap"), ("min_protein_g", "protein_goal")):
            if goal in rec["goal_states"]:
                state = rec["goal_states"][goal]["state"]
                seen.add(state)
                assert (state == "met") == (rec["checks"][check] == "pass"), (s["id"], goal)
        assert r["critic"]["passed"], s["id"]
    assert "met" in seen


# --- closing the gap -------------------------------------------------------------------------------

# The English menu photo (eval/images/menu_english.png). Solo meals combine at most 2 dishes; the
# closest order for 50 g is full Pho Bo + full Pad Thai: protein 20.94 + 24.28 = 45.22 -> 45-67 g,
# "not guaranteed". A full edamame (low 9.5 g) makes the low end 54.72 -> 54 g. Miso soup adds fewer
# kcal but only reaches 49.2 g, so it does not qualify.
GAP_MENU = [("Pho Bo", 13.95), ("Pad Thai", 14.95), ("Beef Chow Fun", 15.5), ("Fried Spring Rolls (3)", 6.95),
            ("Edamame", 5.0), ("Miso Soup", 3.5)]
GAP_GOALS = dict(max_kcal=1800, min_protein_g=50, meal_style="solo")


def test_gap_suggestion_found(embedder):
    r = run(make_fake_llm(embedder), embedder, Goals(**GAP_GOALS), mode="C", dishes=dishes_from(GAP_MENU))
    rec = r["recommendation"]
    assert [(i["portion_label"], i["name_en"]) for i in rec["items"]] == [("full", "Pho Bo"), ("full", "Pad Thai")]
    assert rec["totals"]["protein_g"] == {"low": 45, "typical": 56, "high": 67}
    assert rec["goal_states"]["min_protein_g"]["text"] == \
        "Protein goal not guaranteed: could be as low as 45 g (goal 50 g); most likely about 56 g"
    gap = rec["gap_suggestion"]
    assert gap["found"] and gap["action"] == "add" and gap["portion"] == "full" and gap["added_cost"] == 5.0
    menu = {d["id"]: d for d in r["menu"]["dishes"]}
    assert menu[gap["dish_id"]]["name_en"] == "Edamame"
    assert gap["new_totals"]["protein_g"]["low"] == 54 and gap["new_totals"]["kcal"]["high"] <= 1800
    assert gap["text"] == ("Add a full order of Edamame (+$5.00) to guarantee 50 g protein under the current estimates: "
                           "about 927–1639 kcal and 54–84 g protein in total, $33.90 altogether. "
                           "That is 3 dishes, more than the 2 normally combined for this meal style.")
    check = next(c for c in r["critic"]["checks"] if c["name"] == "gap_suggestion_verified")
    assert check["passed"] and r["critic"]["passed"]


# --- rounding never makes a goal pass -------------------------------------------------------------


def test_totals_round_outward_from_unrounded_values(fake_llm, embedder):
    """Shrimp 31.2 + edamame 9.5 + rice 4.0 = 44.7 g protein. Summing per-item values rounded to the
    nearest gram (31 + 10 + 4) gave 45 and passed a 45 g goal; the total must be 44."""
    rows = [("Salt and Pepper Shrimp", 19.95), ("Edamame", 5.0), ("Steamed Rice", 2.0)]
    dishes = dishes_from(rows)
    recs = match_and_estimate(dishes, fake_llm, embedder, Trace())
    items = [_item(d, recs[d.id]["estimate"], 1.0) for d in dishes]
    raw_low = sum(i["raw"]["protein_g"]["low"] for i in items)
    assert 44 < raw_low < 45
    assert sum(i["protein_g"]["low"] for i in items) == 45  # the old, wrong way
    ev = evaluate(items, Goals(min_protein_g=45))
    assert ev["totals"]["protein_g"]["low"] == 44 and ev["checks"]["protein_goal"] == "fail"
    raw_high = sum(i["raw"]["kcal"]["high"] for i in items)
    assert ev["totals"]["kcal"]["high"] == math.ceil(raw_high) >= raw_high


def test_rice_is_not_suggested_to_close_a_45_g_gap(embedder):
    menu = [("Salt and Pepper Shrimp", 19.95), ("Edamame", 5.0), ("Steamed Rice", 2.0), ("Garlic Bok Choy", 11.95)]
    r = run(make_fake_llm(embedder), embedder, Goals(max_kcal=1200, min_protein_g=45, meal_style="solo"), mode="C",
            dishes=dishes_from(menu))
    gap = r["recommendation"]["gap_suggestion"]
    assert gap["found"] is False  # 44.7 g is short of 45 g
    assert r["critic"]["passed"]


def test_unrounded_sum_still_passes_when_it_really_meets_the_goal(fake_llm, embedder):
    """Grader task 3: half General Tso's (11.85 g) + half congee (0.90 g) = 12.75 g >= 12 g. Rounding
    each item down would have wrongly failed it (11 + 0)."""
    dishes = dishes_from([("General Tso's Chicken", 15.0), ("Sweet and Sour Pork", 15.0), ("Plain Congee", 5.0)])
    recs = match_and_estimate(dishes, fake_llm, embedder, Trace())
    res = optimize(dishes, recs, Goals(max_kcal=650, min_protein_g=12))
    assert res["status"] == "feasible"
    assert res["options"][0]["totals"]["protein_g"]["low"] == 12


def test_no_gap_suggestion_when_nothing_works(embedder):
    menu = [("Salt and Pepper Shrimp", 19.95), ("Garlic Bok Choy", 11.95), ("Edamame", 5.0)]
    r = run(make_fake_llm(embedder), embedder, Goals(max_kcal=900, min_protein_g=45, meal_style="solo"), mode="C",
            dishes=dishes_from(menu))
    rec = r["recommendation"]
    assert rec["goal_states"]["min_protein_g"]["state"] == "not_guaranteed"
    gap = rec["gap_suggestion"]
    assert gap["found"] is False
    assert gap["text"].startswith("No single change on this menu")
    assert "45 g protein" in gap["text"]
    assert r["critic"]["passed"]


def test_no_gap_line_when_goals_are_met(embedder):
    r = run(make_fake_llm(embedder), embedder, Goals(max_kcal=900, min_protein_g=30, meal_style="solo"), mode="C",
            dishes=dishes_from(GAP_MENU))
    assert r["recommendation"]["unmet"] == [] and r["recommendation"]["gap_suggestion"] is None


def test_no_gap_line_when_goal_is_clearly_not_met(embedder):
    # Bok choy alone: protein far below 60 g even at the high end -> "not met", no suggestion attempted.
    r = run(make_fake_llm(embedder), embedder, Goals(min_protein_g=60), mode="C", dishes=dishes_from([("Garlic Bok Choy", 11.95)]))
    rec = r["recommendation"]
    assert rec["goal_states"]["min_protein_g"]["state"] == "not_met"
    assert rec["gap_suggestion"] is None


def test_gap_suggestion_respects_avoid_preferences(embedder):
    # Same case as test_gap_suggestion_found, but the user avoids soy: edamame must not be suggested.
    goals = Goals(**{**GAP_GOALS, "preferences": ["no soy"]})
    dishes = dishes_from(GAP_MENU)
    recs = match_and_estimate(dishes, make_fake_llm(embedder), embedder, Trace())
    by_name = {d.name_en: d for d in dishes}
    assert "soy" in recs[by_name["Edamame"].id]["estimate"]["contains"]
    items = [_item(by_name[n], recs[by_name[n].id]["estimate"], 1.0) for n in ("Pho Bo", "Pad Thai")]
    gap = gap_suggestion(items, dishes, recs, goals)
    assert gap is not None
    assert not gap["found"] or gap["dish_id"] != by_name["Edamame"].id


# --- the checks cover the line ---------------------------------------------------------------------


@pytest.fixture
def gap_case(embedder):
    dishes = dishes_from(GAP_MENU)
    recs = match_and_estimate(dishes, make_fake_llm(embedder), embedder, Trace())
    by_name = {d.name_en: d for d in dishes}
    items = [_item(by_name[n], recs[by_name[n].id]["estimate"], 1.0) for n in ("Pho Bo", "Pad Thai")]
    goals = Goals(**GAP_GOALS)
    gap = gap_suggestion(items, dishes, recs, goals)
    states = goal_states(evaluate(items, goals)["totals"], goals)
    return dishes, recs, items, goals, gap, states


def _gap_check(checks):
    return next(c for c in checks if c["name"] == "gap_suggestion_verified")


def test_verify_accepts_the_computed_suggestion(gap_case):
    dishes, recs, items, goals, gap, states = gap_case
    checks = verify_goal_extras(states, gap, items, dishes, recs, goals)
    assert all(c["passed"] for c in checks)


@pytest.mark.parametrize("tamper", [
    lambda g: g.update(text=g["text"].replace("54–84", "58–84")),                              # a number not computed
    lambda g: g["new_totals"]["protein_g"].update(low=g["new_totals"]["protein_g"]["low"] + 5),  # wrong totals
    lambda g: g.update(added_cost=1.0),                                                         # wrong price
    lambda g: g["new_order"].append({"dish_id": "d99", "portion": "full"}),                    # off-menu dish
    lambda g: g.update(new_order=[o for o in g["new_order"] if o["dish_id"] != "d1"]),           # drops a dish
])
def test_verify_rejects_a_tampered_suggestion(gap_case, tamper):
    dishes, recs, items, goals, gap, states = gap_case
    bad = json.loads(json.dumps(gap))
    tamper(bad)
    assert not _gap_check(verify_goal_extras(states, bad, items, dishes, recs, goals))["passed"]


def test_verify_rejects_a_suggestion_that_still_misses(gap_case):
    dishes, recs, items, goals, gap, states = gap_case
    miso = next(d for d in dishes if d.name_en == "Miso Soup")  # reaches only 49.2 g
    new_items = items + [_item(miso, recs[miso.id]["estimate"], 1.0)]
    bad = dict(gap, dish_id=miso.id, added_cost=3.5,
               new_order=[{"dish_id": i["dish_id"], "portion": i["portion_label"]} for i in new_items],
               new_totals=evaluate(new_items, goals)["totals"],
               new_cost=round(sum(i["price"] for i in new_items), 2), text="Add a full order of Miso Soup.")
    assert not _gap_check(verify_goal_extras(states, bad, items, dishes, recs, goals))["passed"]


def test_verify_rejects_a_wrong_label(gap_case):
    dishes, recs, items, goals, gap, states = gap_case
    wrong = json.loads(json.dumps(states))
    wrong["min_protein_g"]["state"] = "met"
    assert not verify_goal_extras(wrong, None, items, dishes, recs, goals)[0]["passed"]
    wrong = json.loads(json.dumps(states))
    wrong["min_protein_g"]["text"] = "Protein goal not guaranteed: could be as low as 38 g (goal 50 g)"
    assert not verify_goal_extras(wrong, None, items, dishes, recs, goals)[0]["passed"]


def test_no_suggestion_text_uses_only_goal_numbers(gap_case):
    dishes, recs, items, goals, gap, states = gap_case
    nothing = {"found": False, "goals": ["min_protein_g"], "text": "No single change on this menu would guarantee 50 g protein."}
    assert all(c["passed"] for c in verify_goal_extras(states, nothing, items, dishes, recs, goals))
    nothing["text"] = "No single change would guarantee 50 g protein; you would need 37 g more."
    assert not _gap_check(verify_goal_extras(states, nothing, items, dishes, recs, goals))["passed"]


# --- frontend --------------------------------------------------------------------------------------


def test_frontend_renders_three_states_and_gap_line():
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert 'not_guaranteed: ["unconfirmed", "⚠"]' in page and 'met: ["pass", "✓"]' in page and 'not_met: ["fail", "✗"]' in page
    assert "rec.gap_suggestion" in page and "goalChip(k, v, rec.goal_states)" in page
