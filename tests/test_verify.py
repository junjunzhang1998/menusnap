"""verify_order catches every kind of error the generator can make."""

import pytest

from conftest import dishes_from
from menusnap.estimate import match_and_estimate
from menusnap.generate import fallback_output, options_payload
from menusnap.llm import Trace
from menusnap.optimize import optimize
from menusnap.schemas import Goals, OrderLine
from menusnap.verify import verify_order


@pytest.fixture
def case(fake_llm, embedder):
    dishes = dishes_from([("Kung Pao Chicken", 15.0), ("Beef with Broccoli", 16.0), ("Hot and Sour Soup", 5.0),
                          ("Salt and Pepper Shrimp", 19.0), ("Steamed Rice", None)])
    recs = match_and_estimate(dishes, fake_llm, embedder, Trace())
    goals = Goals(max_kcal=950, min_protein_g=40, budget=40)
    opt = optimize(dishes, recs, goals)
    payload = options_payload(goals, opt, {})
    good = fallback_output(opt["options"][0], opt["status"], goals)
    return dishes, recs, goals, opt, payload, good


def run(case, output, with_options=True):
    dishes, recs, goals, opt, payload, _ = case
    return verify_order(output, dishes, recs, goals, payload, opt["options"] if with_options else None)


def failed(report):
    return {c["name"] for c in report["checks"] if not c["passed"]}


def test_correct_answer_passes(case):
    report = run(case, case[5])
    assert report["passed"], failed(report)


def test_hallucinated_dish_id_fails(case):
    out = case[5].model_copy(update={"order": case[5].order + [OrderLine(dish_id="d99", portion="full")]})
    report = run(case, out)
    assert "dishes_on_menu" in failed(report) and report["hallucinated_dish_ids"] == ["d99"]


def test_changed_portion_is_not_an_option(case):
    first = case[5].order[0]
    flipped = OrderLine(dish_id=first.dish_id, portion="half" if first.portion == "full" else "full")
    out = case[5].model_copy(update={"order": [flipped] + case[5].order[1:]})
    assert "order_is_an_optimizer_option" in failed(run(case, out))


def test_wrong_totals_fail(case):
    totals = case[5].claimed_totals.model_copy(update={"kcal_high": 500})
    out = case[5].model_copy(update={"claimed_totals": totals})
    assert "claimed_totals_match" in failed(run(case, out))


def test_invented_number_in_text_fails(case):
    out = case[5].model_copy(update={"explanation": case[5].explanation + " That is only 432 kcal."})
    report = run(case, out)
    assert "numbers_in_text_match" in failed(report) and "432" in report["mismatched_numbers"]


def test_correct_goal_arithmetic_is_allowed(case):
    t = run(case, case[5])["recomputed"]["totals"]
    gap = 950 - t["kcal"]["high"]
    out = case[5].model_copy(update={"explanation": case[5].explanation + f" That leaves {gap} kcal under the cap."})
    assert run(case, out)["passed"]


def test_dishonest_claim_fails(case):
    dishes, recs, goals, opt, payload, good = case
    # Order the rice (no price) and claim the budget is met.
    out = good.model_copy(update={"order": [OrderLine(dish_id="d5", portion="full")]})
    report = verify_order(out, dishes, recs, goals, payload, None)
    names = failed(report)
    assert "budget" in names and "claims_match_checks" in names


def test_disclosed_unmet_goal_passes_goal_check(fake_llm, embedder):
    dishes = dishes_from([("Stir-fried Greens", 12.0), ("Plain Congee", 6.0)])
    recs = match_and_estimate(dishes, fake_llm, embedder, Trace())
    goals = Goals(min_protein_g=50)
    opt = optimize(dishes, recs, goals)
    payload = options_payload(goals, opt, {})
    out = fallback_output(opt["options"][0], opt["status"], goals)
    assert out.claims.meets_protein_goal is False
    report = verify_order(out, dishes, recs, goals, payload, opt["options"])
    assert report["passed"], failed(report)
    lie = out.model_copy(update={"claims": out.claims.model_copy(update={"meets_protein_goal": True})})
    assert {"protein_goal", "claims_match_checks"} <= failed(verify_order(lie, dishes, recs, goals, payload, opt["options"]))


def test_off_menu_dish_named_fails(case):
    out = case[5].model_copy(update={"explanation": case[5].explanation + " You could also try the pad thai."})
    report = run(case, out)
    assert "no_off_menu_dishes_named" in failed(report) and report["off_menu_named"] == ["pad thai"]


def test_avoided_ingredient_fails(case):
    dishes, recs, _, opt, payload, good = case
    goals = Goals(preferences=["no peanuts"])
    out = good.model_copy(update={"order": [OrderLine(dish_id="d1", portion="half")]})
    assert "respects_avoid_preferences" in failed(verify_order(out, dishes, recs, goals, payload, None))


def test_duplicate_and_empty_orders_fail(case):
    dup = case[5].model_copy(update={"order": [case[5].order[0], case[5].order[0]]})
    assert "no_duplicate_dishes" in failed(run(case, dup))
    empty = case[5].model_copy(update={"order": []})
    assert "order_not_empty" in failed(run(case, empty))
