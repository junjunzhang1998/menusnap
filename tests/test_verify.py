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
    assert out.claims.protein_goal == "fails" and out.claims.overall == "fails"
    report = verify_order(out, dishes, recs, goals, payload, opt["options"])
    assert report["passed"], failed(report)
    lie = out.model_copy(update={"claims": out.claims.model_copy(update={"protein_goal": "meets"})})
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


# --- status labels: meets / likely / fails --------------------------------------------------------

# The bilingual eval menu (the old demo photo), goals 800 kcal / 35 g, no pork: full Salt & Pepper Shrimp + half Steamed
# Rice is 386-787 kcal and 33/42/51 g protein -> "Likely meets (protein could dip to 33 g)".
DEMO = [("Hot & Sour Soup", 5.5), ("Kung Pao Chicken", 15.95), ("Beef with Broccoli", 16.95), ("Mapo Tofu", 12.95),
        ("Salt & Pepper Shrimp", 19.95), ("Garlic Bok Choy", 11.95), ("Egg Fried Rice", 10.95), ("Steamed Rice", 2.0)]


@pytest.fixture
def likely_case(fake_llm, embedder):
    dishes = dishes_from(DEMO)
    recs = match_and_estimate(dishes, fake_llm, embedder, Trace())
    goals = Goals(max_kcal=800, min_protein_g=35, preferences=["no pork"])
    opt = optimize(dishes, recs, goals)
    payload = options_payload(goals, opt, {})
    good = fallback_output(opt["options"][0], opt["status"], goals)
    return dishes, recs, goals, opt, payload, good


def test_likely_answer_passes_and_is_labeled(likely_case):
    report = run(likely_case, likely_case[5])
    assert report["passed"], failed(report)
    assert report["recomputed"]["order_status"] == "likely"
    assert report["recomputed"]["order_label"] == "Likely meets (protein could dip to 33 g)"
    out = likely_case[5]
    assert (out.claims.kcal_cap, out.claims.protein_goal, out.claims.overall) == ("meets", "likely", "likely")


@pytest.mark.parametrize("claims, bad", [
    ({"overall": "meets"}, "claims_match_checks"),       # likely claimed as meets
    ({"protein_goal": "meets"}, "claims_match_checks"),
    ({"protein_goal": "fails", "overall": "fails"}, "claims_match_checks"),
    ({"kcal_cap": "likely"}, "claims_match_checks"),
])
def test_wrong_status_claims_fail(likely_case, claims, bad):
    out = likely_case[5]
    out = out.model_copy(update={"claims": out.claims.model_copy(update=claims)})
    assert bad in failed(run(likely_case, out))


@pytest.mark.parametrize("text", [
    "Meets your goals with shrimp and a little rice.",
    "Your protein goal is met with the shrimp.",
    "This order is guaranteed to hit 35 g protein.",
    "It meets all your goals.",
    "All goals are met under these estimates.",
])
def test_text_never_calls_a_likely_goal_met_or_guaranteed(likely_case, text):
    out = likely_case[5].model_copy(update={"explanation": text})
    assert "status_wording" in failed(run(likely_case, out))


@pytest.mark.parametrize("text", [
    "Likely meets your goals: protein could dip to 33 g (goal 35 g), but about 42 g is typical.",
    "The shrimp likely meets your protein goal; 35 g is not guaranteed at the low end.",
    "Shrimp with half a bowl of rice stays under the 800 kcal cap and likely reaches 35 g protein.",
])
def test_hedged_likely_wording_passes(likely_case, text):
    out = likely_case[5].model_copy(update={"explanation": text})
    report = run(likely_case, out)
    assert "status_wording" not in failed(report), report["checks"]


def test_meets_wording_allowed_when_status_meets(case):
    report = run(case, case[5])
    assert report["recomputed"]["order_status"] == "meets"
    out = case[5].model_copy(update={"explanation": "Meets your goals, even at the cautious end of each range."})
    assert run(case, out)["passed"]


def test_fails_cannot_be_called_meets(fake_llm, embedder):
    dishes = dishes_from([("Stir-fried Greens", 12.0), ("Plain Congee", 6.0)])
    recs = match_and_estimate(dishes, fake_llm, embedder, Trace())
    goals = Goals(min_protein_g=50)
    opt = optimize(dishes, recs, goals)
    out = fallback_output(opt["options"][0], opt["status"], goals)
    assert out.explanation.startswith("Doesn't meet your goals")
    bad = out.model_copy(update={"explanation": "Meets your goals."})
    assert "status_wording" in failed(verify_order(bad, dishes, recs, goals, options_payload(goals, opt, {}), opt["options"]))


def test_explanation_limited_to_two_sentences(likely_case):
    long = likely_case[5].model_copy(update={"explanation": "Shrimp is lean. Rice adds a little. It is a fine choice."})
    assert "explanation_is_short" in failed(run(likely_case, long))
    two = likely_case[5].model_copy(update={"explanation": "Shrimp is lean. Rice adds a little."})
    assert "explanation_is_short" not in failed(run(likely_case, two))
