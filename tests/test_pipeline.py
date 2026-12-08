"""The whole pipeline in modes A, B, C with scripted fake LLMs."""

import json

import pytest

from conftest import dishes_from, load_scenarios
from eval.checks import run_checks, scenario_dishes, scenario_fallback, scenario_goals
from eval.fakes import make_fake_llm
from menusnap.generate import fallback_output
from menusnap.llm import FakeLLM, ToolCall
from menusnap.pipeline import run
from menusnap.schemas import CriticVerdict, Goals, ParsedDish, ParsedMenu

MENU = [("Kung Pao Chicken", 15.0), ("Beef with Broccoli", 16.0), ("Hot and Sour Soup", 5.0), ("Salt and Pepper Shrimp", 19.0)]
GOALS = Goals(max_kcal=950, min_protein_g=40, budget=40)


def scripted(generator_outputs, verdicts=None, call_tool=True, base=None):
    """Fake LLM: generator answers come from a list (or a function of the payload), critic from `verdicts`."""
    base = base or make_fake_llm()
    state = {"gen": 0, "verdict": 0}

    def handler(stage, messages, rf, tools):
        if stage in ("generate", "revise"):
            payload = json.loads(messages[1]["content"])
            out = generator_outputs[min(state["gen"], len(generator_outputs) - 1)]
            state["gen"] += 1
            return out(payload) if callable(out) else out
        if stage == "critic_tool":
            if not call_tool:
                return "I'll just answer."
            order = json.loads(messages[1]["content"])["recommendation"]["order"]
            return [ToolCall(id="c1", name="verify_order", arguments={"order": order})]
        if stage == "critic_verdict":
            v = (verdicts or [CriticVerdict(approve=True)])[min(state["verdict"], len(verdicts or [1]) - 1)]
            state["verdict"] += 1
            return v
        return base.handler(stage, messages, rf, tools)
    return FakeLLM(handler), state


def good(payload):
    return fallback_output(payload["options"][0], payload["status"], Goals(**payload["goals"]))


def bad_numbers(payload):
    out = good(payload)
    return out.model_copy(update={"explanation": "Only 123 kcal and 99 g protein!"})


def test_mode_c_accepts_a_correct_answer(embedder):
    llm, state = scripted([good])
    r = run(llm, embedder, GOALS, mode="C", dishes=dishes_from(MENU))
    assert r["status"] == "ok" and r["critic"]["accepted"] and r["critic"]["revisions"] == 0
    assert r["critic"]["rounds"][0]["tool"]["called_by_model"]
    assert r["recommendation"]["unmet"] == []


def test_mode_c_revises_until_numbers_match(embedder):
    llm, state = scripted([bad_numbers, good])
    r = run(llm, embedder, GOALS, mode="C", dishes=dishes_from(MENU))
    assert r["critic"]["revisions"] == 1 and r["critic"]["accepted"] and not r["critic"]["fallback_used"]
    first = r["critic"]["rounds"][0]
    assert not first["passed"] and any(c["name"] == "numbers_in_text_match" for c in first["failed_checks"])
    # the revision prompt carried the failed check
    revise_msgs = [m for s, m in llm.log if s == "revise"][0]
    assert "numbers_in_text_match" in revise_msgs[-1]["content"]


def test_llm_approval_cannot_override_failed_check(embedder):
    llm, state = scripted([bad_numbers], verdicts=[CriticVerdict(approve=True)])
    r = run(llm, embedder, GOALS, mode="C", dishes=dishes_from(MENU))
    assert r["critic"]["revisions"] == 2  # max revisions used
    assert all(not rd["approve"] for rd in r["critic"]["rounds"])
    assert r["critic"]["rounds"][0]["tool"].get("llm_approved_despite_failure")
    assert r["critic"]["fallback_used"] and r["critic"]["passed"]
    assert "123" not in r["recommendation"]["explanation"]


def test_verify_tool_is_forced_if_model_skips_it(embedder):
    llm, _ = scripted([good], call_tool=False)
    r = run(llm, embedder, GOALS, mode="C", dishes=dishes_from(MENU))
    assert r["critic"]["rounds"][0]["tool"]["forced_by_harness"]
    assert r["critic"]["accepted"]


def test_llm_critic_comments_alone_do_not_block_after_revisions(embedder):
    picky = CriticVerdict(approve=False, issues=["Mention the shrimp is fried."], revision_instructions="Say it is fried.")
    llm, _ = scripted([good], verdicts=[picky])
    r = run(llm, embedder, GOALS, mode="C", dishes=dishes_from(MENU))
    assert r["critic"]["revisions"] == 2 and r["critic"]["accepted"] and not r["critic"]["fallback_used"]
    assert any("fried" in w for w in r["warnings"])


def test_mode_b_measures_but_does_not_revise(embedder):
    llm, state = scripted([bad_numbers])
    r = run(llm, embedder, GOALS, mode="B", dishes=dishes_from(MENU))
    assert state["gen"] == 1 and r["critic"]["measured_only"]
    assert not r["critic"]["passed"] and r["metrics"]["mismatched_numbers"]


def test_mode_a_has_no_optimizer(embedder):
    def a_answer(payload):
        assert "menu" in payload and "options" not in payload
        from menusnap.schemas import ClaimedTotals, Claims, GeneratorOutput, OrderLine
        return GeneratorOutput(order=[OrderLine(dish_id="d99", portion="full")],
                               claimed_totals=ClaimedTotals(kcal_low=1, kcal_high=2, protein_low_g=3, protein_high_g=4, cost=5),
                               claims=Claims(kcal_cap="meets", protein_goal="meets", within_budget="yes", overall="meets"),
                               summary="Order the lobster.", explanation="Great.", uncertainty_note="")
    llm, _ = scripted([a_answer])
    r = run(llm, embedder, GOALS, mode="A", dishes=dishes_from(MENU))
    assert "optimizer" not in r
    assert r["metrics"]["hallucinated_dish_ids"] == ["d99"]


def test_unreadable_photo_asks_user(embedder):
    def handler(stage, messages, rf, tools):
        return ParsedMenu(dishes=[], legible=False, issues=["too dark"])
    r = run(FakeLLM(handler), embedder, Goals(), mode="C", image=b"img")
    assert r["status"] == "needs_input" and "too dark" in r["message"]


def test_unreadable_photo_falls_back_to_typed_text(embedder):
    base = make_fake_llm()

    def handler(stage, messages, rf, tools):
        if stage == "parse":
            has_image = any(p["type"] == "image_url" for p in messages[0]["content"])
            if has_image:
                return ParsedMenu(dishes=[], legible=False, issues=["blurry"])
            return ParsedMenu(dishes=[ParsedDish(name_original="Wonton Soup", name_en="Wonton Soup", price=8.0)], legible=True)
        return base.handler(stage, messages, rf, tools)
    r = run(FakeLLM(handler), embedder, Goals(max_kcal=600), mode="C", image=b"img", text="Wonton Soup 8.00")
    assert r["status"] == "ok" and r["menu"]["source"] == "text (photo unreadable)"


def test_goals_written_in_text_fill_empty_fields(embedder):
    base = make_fake_llm()

    def handler(stage, messages, rf, tools):
        if stage == "parse":
            return ParsedMenu(dishes=[ParsedDish(name_original="Pho", name_en="Pho", price=13.0)], legible=True,
                              goals={"max_kcal": 700, "preferences": ["no pork"]})
        return base.handler(stage, messages, rf, tools)
    r = run(FakeLLM(handler), embedder, Goals(), mode="B", text="Pho 13. under 700 kcal, no pork")
    assert r["goals"]["max_kcal"] == 700 and "no pork" in r["goals"]["preferences"]


@pytest.mark.parametrize("scenario", load_scenarios(), ids=lambda s: s["id"])
def test_offline_scenarios_pass_in_mode_c(scenario, embedder):
    r = run(make_fake_llm(embedder), embedder, scenario_goals(scenario), mode="C", dishes=scenario_dishes(scenario),
            fallback=scenario_fallback(scenario))
    failed = [c for c in run_checks(scenario, r) if not c["passed"]]
    assert not failed, failed
