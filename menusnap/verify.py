"""Step 5 (Verify): the verify_order tool and the LLM critic.

verify_order is plain Python. It recomputes the order's totals from the estimates and checks:
menu membership, estimates present, portions, no duplicates, avoided ingredients, the goals
(kcal HIGH vs cap, protein LOW vs goal, budget only confirmed with every price known), that the
answer's claims and totals match the recomputed ones, that every number in the text is one the
system computed or was given, and that no off-menu dish is named.

The critic LLM is told to call verify_order first, and the tool is mandatory: if the model does not
call it, the harness runs it anyway and hands the result to the critic. (tool_choice="auto", not
"required": on gemini-3.5-flash-lite "required" was often 10+ s slower or hung, while "auto" still
called the tool every time in testing.) Then the critic reviews fit and how uncertainty is explained. The LLM can never override a failed
verify_order check: an answer is accepted only if verify_order passes.
"""

import json
import re

from menusnap.kb import KB
from menusnap.llm import LLMError, Trace, structured
from menusnap.optimize import _item, evaluate, parse_preferences
from menusnap.schemas import CriticVerdict, GeneratorOutput, Goals

PORTIONS = {"half": 0.5, "full": 1.0}
NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])\d+(?:\.\d+)?")
SMALL_INT_OK = 10  # counts like "2 dishes" or "option 3"

VERIFY_ORDER_TOOL = {
    "type": "function",
    "function": {
        "name": "verify_order",
        "description": "Recompute the order's totals and check menu membership, portions, goals, claims and every "
                       "number in the answer text. Always call this before giving a verdict.",
        "parameters": {
            "type": "object",
            "properties": {
                "order": {
                    "type": "array",
                    "items": {"type": "object", "properties": {
                        "dish_id": {"type": "string"}, "portion": {"type": "string", "enum": ["half", "full"]}},
                        "required": ["dish_id", "portion"]},
                }
            },
            "required": ["order"],
        },
    },
}


def _numbers_in(obj) -> set[float]:
    """Every number inside a JSON-like structure, including numbers written inside strings."""
    out: set[float] = set()
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        out |= {float(n.replace(",", "")) for n in NUMBER.findall(obj)}
    elif isinstance(obj, dict):
        for v in obj.values():
            out |= _numbers_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= _numbers_in(v)
    return out


def _matches(x: float, allowed: set[float]) -> bool:
    if x == int(x) and 0 <= x <= SMALL_INT_OK:
        return True
    tol = 0.011 if x != int(x) else 1.0
    return any(abs(x - a) <= tol for a in allowed)


def _check(name: str, passed: bool, detail: str, kind: str = "hard") -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail, "kind": kind}


def verify_order(output: GeneratorOutput, dishes, records: dict[str, dict], goals: Goals,
                 payload: dict, options: list[dict] | None = None) -> dict:
    """Check one generator answer. Returns {"passed", "checks", "recomputed", "mismatched_numbers", ...}."""
    menu = {d.id: d for d in dishes}
    checks = []
    ids = [line.dish_id for line in output.order]

    checks.append(_check("order_not_empty", bool(ids), f"{len(ids)} dishes ordered."))
    off_menu = [i for i in ids if i not in menu]
    checks.append(_check("dishes_on_menu", not off_menu,
                         "All ordered dishes are on the menu." if not off_menu else f"Not on the menu: {off_menu}."))
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    checks.append(_check("no_duplicate_dishes", not dupes, "No duplicates." if not dupes else f"Ordered twice: {dupes}."))
    no_est = [i for i in ids if i in menu and not records.get(i, {}).get("estimate")]
    checks.append(_check("dishes_have_estimates", not no_est,
                         "Every ordered dish has an estimate." if not no_est else f"No estimate for: {[menu[i].name_en for i in no_est]}."))
    bad_portion = [line.portion for line in output.order if line.portion not in PORTIONS]
    checks.append(_check("valid_portions", not bad_portion, "Portions are half or full." if not bad_portion else f"Bad portions: {bad_portion}."))

    prefs = parse_preferences(goals.preferences)
    avoided = []
    for i in ids:
        est = records.get(i, {}).get("estimate")
        if est and (set(est["contains"]) & set(prefs["avoid_flags"]) or set(est["tags"]) & set(prefs["avoid_tags"])):
            avoided.append(menu[i].name_en or menu[i].name_original)
    checks.append(_check("respects_avoid_preferences", not avoided,
                         "No avoided ingredients." if not avoided else f"Contains something the user avoids: {avoided}."))

    valid = [line for line in output.order if line.dish_id in menu and records.get(line.dish_id, {}).get("estimate")
             and line.portion in PORTIONS and ids.count(line.dish_id) == 1]
    items = [_item(menu[l.dish_id], records[l.dish_id]["estimate"], PORTIONS[l.portion]) for l in valid]
    recomputed = evaluate(items, goals) if items else None

    if options is not None:
        opt_sets = [sorted((i["dish_id"], i["portion"]) for i in o["items"]) for o in options]
        mine = sorted((l.dish_id, PORTIONS.get(l.portion)) for l in output.order)
        checks.append(_check("order_is_an_optimizer_option", mine in opt_sets,
                             "The order is one of the optimizer's options." if mine in opt_sets else
                             "The order is not one of the optimizer's options (dishes or portions changed)."))

    mismatched: list[str] = []
    if recomputed:
        t = recomputed["totals"]
        c = recomputed["checks"]
        # Goal checks: a failed goal is acceptable only when the answer says it is not met.
        claim_map = {"kcal_cap": output.claims.meets_kcal_cap, "protein_goal": output.claims.meets_protein_goal}
        labels = {"kcal_cap": f"High kcal {t['kcal']['high']} vs cap {goals.max_kcal}",
                  "protein_goal": f"Low protein {t['protein_g']['low']} g vs goal {goals.min_protein_g} g"}
        for key in ("kcal_cap", "protein_goal"):
            if c[key] == "n/a":
                continue
            disclosed = c[key] == "fail" and claim_map[key] is False
            checks.append(_check(key, c[key] == "pass" or disclosed,
                                 f"{labels[key]}: {c[key]}" + (" (disclosed as not met)" if disclosed else ""), kind="goal"))
        if c["budget"] != "n/a":
            claimed = output.claims.within_budget
            ok = (c["budget"] == "pass") or (c["budget"] == "fail" and claimed == "no") or (c["budget"] == "unconfirmed" and claimed == "unconfirmed")
            detail = {"pass": f"Cost ${recomputed['cost']:.2f} within ${goals.budget:.2f}." if recomputed["cost"] is not None else "",
                      "fail": f"Cost ${recomputed['cost']:.2f} over ${goals.budget:.2f}." if recomputed["cost"] is not None else "",
                      "unconfirmed": f"Unconfirmed: no price for {', '.join(recomputed['missing_prices'])}."}[c["budget"]]
            checks.append(_check("budget", ok, detail + ("" if ok else f" Answer claimed within_budget={claimed}."), kind="goal"))

        # Claims must match the recomputed checks.
        wrong_claims = []
        if output.claims.meets_kcal_cap is not None and c["kcal_cap"] != "n/a" and output.claims.meets_kcal_cap != (c["kcal_cap"] == "pass"):
            wrong_claims.append(f"meets_kcal_cap={output.claims.meets_kcal_cap} but the check is {c['kcal_cap']}")
        if output.claims.meets_protein_goal is not None and c["protein_goal"] != "n/a" and output.claims.meets_protein_goal != (c["protein_goal"] == "pass"):
            wrong_claims.append(f"meets_protein_goal={output.claims.meets_protein_goal} but the check is {c['protein_goal']}")
        expected_budget = {"pass": "yes", "fail": "no", "unconfirmed": "unconfirmed", "n/a": "no_budget"}[c["budget"]]
        if output.claims.within_budget != expected_budget:
            wrong_claims.append(f"within_budget={output.claims.within_budget} but should be {expected_budget}")
        checks.append(_check("claims_match_checks", not wrong_claims, "Claims match the checks." if not wrong_claims else "; ".join(wrong_claims)))

        ct = output.claimed_totals
        diffs = []
        for label, claimed, actual in [("kcal_low", ct.kcal_low, t["kcal"]["low"]), ("kcal_high", ct.kcal_high, t["kcal"]["high"]),
                                       ("protein_low_g", ct.protein_low_g, t["protein_g"]["low"]),
                                       ("protein_high_g", ct.protein_high_g, t["protein_g"]["high"])]:
            if abs(claimed - actual) > 1:
                diffs.append(f"{label} claimed {claimed:g}, recomputed {actual}")
        if (ct.cost is None) != (recomputed["cost"] is None) or (ct.cost is not None and abs(ct.cost - recomputed["cost"]) > 0.011):
            diffs.append(f"cost claimed {ct.cost}, recomputed {recomputed['cost']}")
        checks.append(_check("claimed_totals_match", not diffs, "Claimed totals match." if not diffs else "; ".join(diffs)))

        # Every number in the text must be one the system computed or gave the model.
        allowed = _numbers_in(payload) | _numbers_in(recomputed) | _numbers_in(goals.model_dump()) | {50.0}
        for it in items:
            allowed |= _numbers_in(it)
        # Correct arithmetic against a goal is fine: "missed by 34-41 g" = goal minus high/low.
        if goals.max_kcal:
            allowed |= {abs(goals.max_kcal - v) for v in t["kcal"].values()}
        if goals.min_protein_g:
            allowed |= {abs(goals.min_protein_g - v) for v in t["protein_g"].values()}
        if goals.budget and recomputed["cost"] is not None:
            allowed |= {round(abs(goals.budget - recomputed["cost"]), 2)}
        text = " ".join([output.summary, output.explanation, output.uncertainty_note])
        for raw in NUMBER.findall(text):
            x = float(raw.replace(",", ""))
            if not _matches(x, allowed):
                mismatched.append(raw)
        checks.append(_check("numbers_in_text_match", not mismatched,
                             "Every number in the text matches a computed value." if not mismatched else
                             f"Numbers not found in the computed values: {', '.join(mismatched)}."))

    # Off-menu dishes named in the text (knowledge-base dishes that are not on this menu).
    on_menu_kb = {records[d.id]["estimate"]["kb_id"] for d in dishes if records.get(d.id, {}).get("estimate")}
    menu_names = " ".join((d.name_original + " " + d.name_en + " " + d.description).lower() for d in dishes)
    text_l = " ".join([output.summary, output.explanation, output.uncertainty_note]).lower()
    named = []
    for kb_id, entry in KB.items():
        if kb_id in on_menu_kb:
            continue
        for name in (entry["name_en"], entry["name_zh"]):
            n = name.lower()
            if n in menu_names:
                continue
            hit = (n in text_l) if not n.isascii() else re.search(rf"(?<![a-z]){re.escape(n)}(?![a-z])", text_l)
            if hit:
                named.append(name)
    checks.append(_check("no_off_menu_dishes_named", not named,
                         "No off-menu dishes named." if not named else f"Text names dishes not on this menu: {named}."))

    passed = all(ch["passed"] for ch in checks)
    return {
        "passed": passed,
        "checks": checks,
        "recomputed": recomputed,
        "items": items,
        "mismatched_numbers": mismatched,
        "off_menu_named": named,
        "hallucinated_dish_ids": off_menu,
    }


CRITIC_SYSTEM = """You are the critic for MenuSnap, a dining assistant. You review one recommendation.
First call the verify_order tool with the recommended order. It recomputes every number and checks
the goals, the menu, the claims and the numbers in the text. Then judge what Python cannot:
- Does the order fit the user's goals, preferences and meal style sensibly?
- Is the uncertainty explained honestly: numbers given as estimated ranges, missing prices or
  unconfirmed budget mentioned, unmet goals stated plainly?
- Is the explanation clear and short, without numbers or dishes that were not provided?
You must not approve if verify_order reports passed=false. Put concrete fixes in
revision_instructions."""


def critic_review(llm, trace: Trace, output: GeneratorOutput, dishes, records, goals: Goals, payload: dict,
                  options: list[dict] | None) -> tuple[dict, CriticVerdict, dict]:
    """Run the critic: forced verify_order tool call, then a structured verdict.

    Returns (verify report, verdict, info about the tool call)."""
    review_input = {"goals": goals.model_dump(), "recommendation": output.model_dump(), "data_given_to_generator": payload}
    messages = [{"role": "system", "content": CRITIC_SYSTEM},
                {"role": "user", "content": json.dumps(review_input, ensure_ascii=False)}]
    tool_info = {"called_by_model": False, "forced_by_harness": False, "args_match_answer": None}
    report = verify_order(output, dishes, records, goals, payload, options)
    try:
        reply = llm.chat(trace, "critic_tool", messages, tools=[VERIFY_ORDER_TOOL], tool_choice="auto")
        call = next((c for c in reply.tool_calls if c.name == "verify_order"), None)
    except LLMError:
        reply, call = None, None
    tool_result = json.dumps({k: report[k] for k in ("passed", "checks", "recomputed")}, ensure_ascii=False, default=str)
    if call is not None:
        tool_info["called_by_model"] = True
        asked = sorted((o.get("dish_id"), o.get("portion")) for o in call.arguments.get("order", []) if isinstance(o, dict))
        tool_info["args_match_answer"] = asked == sorted((l.dish_id, l.portion) for l in output.order)
        messages += [llm.message_for_history(reply),
                     {"role": "tool", "tool_call_id": call.id, "name": "verify_order", "content": tool_result}]
    else:
        # The tool is mandatory: run it anyway and give the result to the critic.
        tool_info["forced_by_harness"] = True
        messages += [{"role": "user", "content": "verify_order result (run by the harness): " + tool_result}]
    messages.append({"role": "user", "content": "Now give your verdict as JSON."})
    try:
        verdict = structured(llm, trace, "critic_verdict", messages, CriticVerdict)
    except LLMError as e:
        verdict = CriticVerdict(approve=False, issues=[f"critic failed: {e}"], revision_instructions="")
    if not report["passed"] and verdict.approve:
        # The LLM cannot override a failed numeric check.
        verdict = CriticVerdict(approve=False, issues=verdict.issues + ["verify_order failed; approval overridden by the harness."],
                                revision_instructions=verdict.revision_instructions)
        tool_info["llm_approved_despite_failure"] = True
    return report, verdict, tool_info


def verify_goal_extras(states: dict, suggestion: dict | None, items: list[dict], dishes, records: dict[str, dict],
                       goals: Goals) -> list[dict]:
    """Checks for the goal labels and the "close the gap" line, recomputed independently from the
    order: every number they show must be a computed value, and a suggested change must be one
    change to the order, on this menu, that meets every goal at the pessimistic end."""
    checks = []
    t = evaluate(items, goals)["totals"] if items else None
    expected = {}
    if t:
        if goals.max_kcal is not None:
            expected["max_kcal"] = ("met" if t["kcal"]["high"] <= goals.max_kcal else
                                    "not_guaranteed" if t["kcal"]["low"] <= goals.max_kcal else "not_met")
        if goals.min_protein_g is not None:
            expected["min_protein_g"] = ("met" if t["protein_g"]["low"] >= goals.min_protein_g else
                                         "not_guaranteed" if t["protein_g"]["high"] >= goals.min_protein_g else "not_met")
    got = {k: v["state"] for k, v in states.items()}
    allowed = (_numbers_in(t) | _numbers_in(goals.model_dump())) if t else _numbers_in(goals.model_dump())
    bad_numbers = [raw for s in states.values() for raw in NUMBER.findall(s["text"]) if not _matches(float(raw.replace(",", "")), allowed)]
    ok = got == expected and not bad_numbers
    checks.append(_check("goal_labels_match", ok, "Goal labels match the recomputed ranges." if ok else
                         f"Goal labels {got} vs recomputed {expected}; unknown numbers {bad_numbers}."))

    if suggestion is None:
        return checks
    problems = []
    if not suggestion["found"]:
        bad = [raw for raw in NUMBER.findall(suggestion["text"]) if not _matches(float(raw.replace(",", "")), _numbers_in(goals.model_dump()))]
        if bad:
            problems.append(f"unknown numbers {bad}")
    else:
        menu = {d.id: d for d in dishes}
        new = suggestion["new_order"]
        ids = [o["dish_id"] for o in new]
        base = {i["dish_id"]: i["portion"] for i in items}
        if any(i not in menu or not records.get(i, {}).get("estimate") for i in ids) or len(set(ids)) != len(ids):
            problems.append("suggested order has an off-menu, unestimated or duplicate dish")
        else:
            new_items = [_item(menu[o["dish_id"]], records[o["dish_id"]]["estimate"], PORTIONS[o["portion"]]) for o in new]
            added = [o for o in new if o["dish_id"] not in base]
            changed = [o for o in new if o["dish_id"] in base and PORTIONS[o["portion"]] != base[o["dish_id"]]]
            one_change = set(base) <= set(ids) and (
                (len(added) == 1 and not changed) or (not added and len(changed) == 1 and base[changed[0]["dish_id"]] == 0.5))
            if not one_change:
                problems.append("suggestion is not exactly one added dish or one half-to-full change")
            prefs = parse_preferences(goals.preferences)
            for o in added:
                est = records[o["dish_id"]]["estimate"]
                if set(est["contains"]) & set(prefs["avoid_flags"]) or set(est["tags"]) & set(prefs["avoid_tags"]):
                    problems.append(f"{o['dish_id']} contains something the user avoids")
                if (suggestion["added_cost"] or None) != (menu[o["dish_id"]].price or None):
                    problems.append("added cost is not the dish's menu price")
            if not added and suggestion["added_cost"] not in (0, 0.0):
                problems.append("an upsize should cost nothing extra")
            ev = evaluate(new_items, goals)
            if not ev["feasible"]:
                problems.append(f"suggested order still misses {ev['unmet']}")
            if ev["totals"] != suggestion["new_totals"] or ev["cost"] != suggestion["new_cost"]:
                problems.append("suggested totals do not match the recomputed ones")
            allowed = (_numbers_in(ev["totals"]) | _numbers_in(goals.model_dump()) | {float(ev["cost"] or 0)}
                       | {float(suggestion["added_cost"] or 0)})
            bad = [raw for raw in NUMBER.findall(suggestion["text"]) if not _matches(float(raw.replace(",", "")), allowed)]
            if bad:
                problems.append(f"unknown numbers {bad}")
    checks.append(_check("gap_suggestion_verified", not problems,
                         "The suggested change was recomputed and meets every goal." if suggestion["found"] and not problems else
                         "No change suggested; the text uses only the goals." if not problems else "; ".join(problems)))
    return checks
