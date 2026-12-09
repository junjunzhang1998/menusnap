"""The optimizer: enumeration, goal statuses, budget rules, preferences, alternatives.
Status logic, strictness and ranking are tested in detail in test_goal_status.py."""

import math
from itertools import combinations, product

import pytest

from conftest import dishes_from
from menusnap.estimate import match_and_estimate
from menusnap.llm import Trace
from menusnap.optimize import optimize, parse_preferences
from menusnap.schemas import Goals


def setup(rows, fake_llm, embedder):
    dishes = dishes_from(rows)
    return dishes, match_and_estimate(dishes, fake_llm, embedder, Trace())


MENU = [("Kung Pao Chicken", 15.0), ("Beef with Broccoli", 16.0), ("Hot and Sour Soup", 5.0),
        ("Egg Fried Rice", 10.0), ("Salt and Pepper Shrimp", 19.0), ("Steamed Rice", 2.0)]


def test_kcal_cap_is_strict_and_protein_uses_typical(fake_llm, embedder):
    dishes, recs = setup(MENU, fake_llm, embedder)
    goals = Goals(max_kcal=950, min_protein_g=40)
    res = optimize(dishes, recs, goals)
    assert res["status"] == "feasible"
    for opt in res["options"]:
        assert opt["totals"]["kcal"]["high"] <= 950  # strict: the high estimate
        assert opt["totals"]["protein_g"]["typical"] >= 40  # typical: "likely" is acceptable
        assert opt["order_status"] == ("meets" if opt["totals"]["protein_g"]["low"] >= 40 else "likely")


def test_best_option_matches_independent_brute_force(fake_llm, embedder):
    """With a protein goal, option 1 has the best status of any acceptable order, and it is clearly
    better than every cheaper order with that status: more than 10% of the goal more protein, or
    more than 10% of the cap fewer kcal, without being worse on the other goal."""
    dishes, recs = setup(MENU, fake_llm, embedder)
    goals = Goals(max_kcal=950, min_protein_g=30, budget=40)
    res = optimize(dishes, recs, goals)
    orders = []
    for k in (1, 2, 3):
        for combo in combinations(dishes, k):
            for portions in product((0.5, 1.0), repeat=k):
                s = lambda key, end: sum(recs[d.id]["estimate"]["full_serving"][key][end] * p for d, p in zip(combo, portions))  # noqa: E731
                kcal_hi, kcal_typ = math.ceil(s("kcal", "high") - 1e-9), round(s("kcal", "typical"))
                prot_lo, prot_typ = math.floor(s("protein_g", "low") + 1e-9), round(s("protein_g", "typical"))
                if kcal_hi <= 950 and prot_typ >= 30 and sum(d.price for d in combo) <= 40:
                    orders.append((prot_lo >= 30, round(sum(d.price for d in combo), 2), kcal_typ, prot_typ))
    top = res["options"][0]
    t = top["totals"]
    top_meets, top_k, top_p = top["order_status"] == "meets", t["kcal"]["typical"], t["protein_g"]["typical"]
    assert top_meets == max(o[0] for o in orders)
    for meets, cost, k, p in orders:
        if meets == top_meets and cost < top["cost"]:
            clearly = (top_p - p > 3 and top_k <= k) or (k - top_k > 95 and top_p >= p)
            assert clearly, (cost, k, p, top["cost"], top_k, top_p)


def test_half_portion_charges_full_price(fake_llm, embedder):
    dishes, recs = setup([("General Tso's Chicken", 15.0), ("Plain Congee", 5.0)], fake_llm, embedder)
    res = optimize(dishes, recs, Goals(max_kcal=650, min_protein_g=12))
    opt = res["options"][0]
    halves = [i for i in opt["items"] if i["portion"] == 0.5]
    assert halves, "the cap forces a half portion"
    assert opt["cost"] == sum(i["price"] for i in opt["items"])
    assert any("still charged the full" in t for t in opt["trade_offs"])


def test_missing_price_makes_budget_unconfirmed(fake_llm, embedder):
    dishes, recs = setup([("Pho", None), ("Pad Thai", None)], fake_llm, embedder)
    res = optimize(dishes, recs, Goals(max_kcal=800, budget=25))
    opt = res["options"][0]
    assert opt["cost"] is None and opt["checks"]["budget"] == "unconfirmed"
    assert opt["feasible"]  # unconfirmed is not a failure, but it is said
    assert any("Budget unconfirmed" in t for t in opt["trade_offs"])


def test_confirmed_budget_ranks_above_unconfirmed(fake_llm, embedder):
    dishes, recs = setup([("Salmon Sashimi", None), ("Hainanese Chicken Rice", 13.5), ("Miso Soup", 3.5)], fake_llm, embedder)
    res = optimize(dishes, recs, Goals(max_kcal=900, min_protein_g=30, budget=25))
    assert res["options"][0]["checks"]["budget"] == "pass"


def test_infeasible_returns_closest_with_trade_offs(fake_llm, embedder):
    dishes, recs = setup([("Stir-fried Greens", 12.0), ("Plain Congee", 6.0)], fake_llm, embedder)
    res = optimize(dishes, recs, Goals(min_protein_g=50))
    assert res["status"] == "infeasible"
    assert res["options"] and all("min_protein_g" in o["unmet"] and o["order_status"] == "fails" for o in res["options"])
    assert any("short of the 50 g goal" in t for t in res["options"][0]["trade_offs"])
    assert "No order" in res["diagnostics"]["why_infeasible"][0]


def test_budget_below_cheapest_dish_is_explained(fake_llm, embedder):
    dishes, recs = setup([("Wonton Soup", 9.0), ("Beef Chow Fun", 16.0)], fake_llm, embedder)
    res = optimize(dishes, recs, Goals(budget=6))
    assert res["status"] == "infeasible"
    assert "cheapest priced dish costs $9.00" in res["diagnostics"]["why_infeasible"][0]


def test_unmatched_dishes_are_excluded(fake_llm, embedder):
    dishes, recs = setup([("Peking Duck", 40.0), ("Wonton Soup", 8.0)], fake_llm, embedder)
    res = optimize(dishes, recs, Goals(max_kcal=900))
    assert [e["name"] for e in res["excluded"]] == ["Peking Duck"]
    assert all(i["dish_id"] != "d1" for o in res["options"] for i in o["items"])


@pytest.mark.parametrize("prefs,flags,tags", [
    (["vegetarian"], {"pork", "beef", "chicken", "shellfish", "fish", "other_meat"}, set()),
    (["no peanuts"], {"peanuts"}, set()),
    (["Avoid shellfish"], {"shellfish"}, set()),
    (["不吃猪肉"], {"pork"}, set()),
    (["不吃辣"], set(), {"spicy"}),
    (["not spicy"], set(), {"spicy"}),
])
def test_parse_preferences(prefs, flags, tags):
    p = parse_preferences(prefs)
    assert set(p["avoid_flags"]) == flags and set(p["avoid_tags"]) == tags


def test_unknown_avoid_term_is_flagged_not_silently_ignored():
    p = parse_preferences(["no cilantro", "noodles"])
    assert p["notes"] and "cilantro" in p["notes"][0]
    assert p["likes"] == ["noodles"]


def test_avoid_preferences_exclude_dishes(fake_llm, embedder):
    dishes, recs = setup([("Kung Pao Chicken", 15.0), ("Beef with Broccoli", 16.0), ("Steamed Rice", 2.0)], fake_llm, embedder)
    res = optimize(dishes, recs, Goals(max_kcal=900, preferences=["no peanuts"]))
    assert "Kung Pao Chicken" in [e["name"] for e in res["excluded"]]
    assert all(i["kb_id"] != "kung_pao_chicken" for o in res["options"] for i in o["items"])


def test_meal_style_limits_items(fake_llm, embedder):
    dishes, recs = setup(MENU, fake_llm, embedder)
    solo = optimize(dishes, recs, Goals(max_kcal=3000, meal_style="solo"))
    sharing = optimize(dishes, recs, Goals(max_kcal=3000, meal_style="sharing"))
    assert all(len(o["items"]) <= 2 for o in solo["options"])
    assert max(len(o["items"]) for o in sharing["options"]) == 4


def test_kcal_only_ranks_by_preference(fake_llm, embedder):
    dishes, recs = setup([("Beef Noodle Soup", 14.0), ("Scallion Pancake", 7.0), ("General Tso's Chicken", 15.0)], fake_llm, embedder)
    res = optimize(dishes, recs, Goals(max_kcal=800, preferences=["noodles"]))
    assert "noodles" in res["options"][0]["matched_preferences"]


def test_options_are_distinct_dish_sets(fake_llm, embedder):
    dishes, recs = setup(MENU, fake_llm, embedder)
    res = optimize(dishes, recs, Goals(max_kcal=950, min_protein_g=30))
    sets = [frozenset(i["dish_id"] for i in o["items"]) for o in res["options"]]
    assert len(sets) == len(set(sets)) == 3
