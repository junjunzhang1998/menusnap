"""Step 5 (Verify): the verify_order tool and the LLM critic.

verify_order is plain Python. It recomputes the order's totals from the estimates and checks:
menu membership, estimates present, portions, no duplicates, avoided ingredients, the goal
statuses (meets / likely / fails per goal and overall, see optimize.goal_status; budget only
confirmed with every price known), that the answer's claimed statuses and totals match the
recomputed ones, that the text never calls a "likely" goal "met" or "guaranteed", that the
explanation is 1-2 sentences, that every number in the text is one the system computed or was
given, and that no off-menu dish is named.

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
from menusnap.optimize import GOAL_WORD, _item, evaluate, gap_suggestion, order_label, parse_preferences
from menusnap.schemas import CriticVerdict, GeneratorOutput, Goals

PORTIONS = {"half": 0.5, "full": 1.0}
NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])\d+(?:\.\d+)?")
SMALL_INT_OK = 10  # counts like "2 dishes" or "option 3"
MAX_EXPLANATION_SENTENCES = 2
MAX_EXPLANATION_WORDS = 50

# Wording rules. A phrase counts only when no hedge ("likely", "not", "could", ...) comes shortly
# before it in the same sentence: "Likely meets your goals" and "not guaranteed" are fine.
HEDGE = re.compile(r"\b(?:likely|probably|may|might|could|not|never|no|cannot|without|typical(?:ly)?)\b|n't\b", re.I)
GUARANTEE = re.compile(r"\bguarantee[sd]?\b", re.I)
MEETS_GOALS = re.compile(r"\b(?:meets?|met|hits?|reach(?:es)?)\b(?:\s+\w+){0,3}?\s+goals\b|\bgoals\s+(?:are\s+|were\s+)?(?:all\s+)?met\b", re.I)
GOAL_MET = re.compile(r"\b(?:met|meets?|guarantee[sd]?|within)\b", re.I)
TOPIC = {"min_protein_g": re.compile(r"\bprotein\b", re.I), "max_kcal": re.compile(r"\b(?:calorie|kcal|cap)", re.I)}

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


def _sentences(text: str) -> list[str]:
    return [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip()) if x.strip()]


def _unhedged(text: str, pattern: re.Pattern) -> list[str]:
    hits = []
    for sentence in _sentences(text):
        for m in pattern.finditer(sentence):
            if not HEDGE.search(sentence[max(0, m.start() - 40):m.start()]):
                hits.append(m.group(0))
    return hits


def wording_problems(text: str, ev: dict) -> list[str]:
    """The text must match the computed statuses: never call a "likely" goal "met" or
    "guaranteed", and never say the goals are met unless the order's status is "meets"."""
    problems = []
    likely = [k for k, v in ev["goal_status"].items() if v.get("status") == "likely"]
    if ev["order_status"] != "meets":
        hits = _unhedged(text, MEETS_GOALS)
        if hits:
            problems.append(f"says the goals are met ({', '.join(hits)}) but the status is {ev['order_status']}")
    if likely:
        hits = _unhedged(text, GUARANTEE)
        if hits:
            problems.append(f"says '{hits[0]}' while {', '.join(GOAL_WORD[k] for k in likely)} is only likely")
        for k in likely:
            for sentence in _sentences(text):
                if TOPIC[k].search(sentence) and not MEETS_GOALS.search(sentence) and _unhedged(sentence, GOAL_MET):
                    problems.append(f"calls the {GOAL_WORD[k]} goal met in: '{sentence.strip()}'")
                    break
    return problems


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
        # Goal checks: "meets" and an acceptable "likely" pass; a failed goal passes only when the
        # answer says it fails.
        claim_map = {"kcal_cap": output.claims.kcal_cap, "protein_goal": output.claims.protein_goal}
        gs = recomputed["goal_status"]
        for key, goal in (("kcal_cap", "max_kcal"), ("protein_goal", "min_protein_g")):
            if goal not in gs:
                continue
            g = gs[goal]
            disclosed = g["status"] == "fails" and claim_map[key] == "fails"
            end_used = "high" if goal == "max_kcal" else "low"
            detail = (f"{GOAL_WORD[goal].capitalize()} typical {g['typical']}, {end_used} {g[end_used]} vs "
                      f"{'cap' if goal == 'max_kcal' else 'goal'} {round(g['goal'])} ({g['strictness']}): {g['status']}")
            checks.append(_check(key, g["status"] != "fails" or disclosed,
                                 detail + (" (disclosed as not met)" if disclosed else ""), kind="goal"))
        if c["budget"] != "n/a":
            claimed = output.claims.within_budget
            ok = (c["budget"] == "pass") or (c["budget"] == "fail" and claimed == "no") or (c["budget"] == "unconfirmed" and claimed == "unconfirmed")
            detail = {"pass": f"Cost ${recomputed['cost']:.2f} within ${goals.budget:.2f}." if recomputed["cost"] is not None else "",
                      "fail": f"Cost ${recomputed['cost']:.2f} over ${goals.budget:.2f}." if recomputed["cost"] is not None else "",
                      "unconfirmed": f"Unconfirmed: no price for {', '.join(recomputed['missing_prices'])}."}[c["budget"]]
            checks.append(_check("budget", ok, detail + ("" if ok else f" Answer claimed within_budget={claimed}."), kind="goal"))

        # Claimed statuses must match the recomputed ones (per goal and overall).
        wrong_claims = []
        for key, goal in (("kcal_cap", "max_kcal"), ("protein_goal", "min_protein_g")):
            expected = gs[goal]["status"] if goal in gs else "no_goal"
            if claim_map[key] != expected:
                wrong_claims.append(f"{key}={claim_map[key]} but the status is {expected}")
        if output.claims.overall != recomputed["order_status"]:
            wrong_claims.append(f"overall={output.claims.overall} but the order status is {recomputed['order_status']}")
        expected_budget = {"pass": "yes", "fail": "no", "unconfirmed": "unconfirmed", "n/a": "no_budget"}[c["budget"]]
        if output.claims.within_budget != expected_budget:
            wrong_claims.append(f"within_budget={output.claims.within_budget} but should be {expected_budget}")
        checks.append(_check("claims_match_checks", not wrong_claims, "Claims match the checks." if not wrong_claims else "; ".join(wrong_claims)))

        text_all = " ".join([output.summary, output.explanation, output.uncertainty_note])
        bad_words = wording_problems(text_all, recomputed)
        checks.append(_check("status_wording", not bad_words,
                             f"Wording matches the status ({recomputed['order_label']})." if not bad_words else "; ".join(bad_words)))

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

    n_sent, n_words = len(_sentences(output.explanation)), len(output.explanation.split())
    short = 1 <= n_sent <= MAX_EXPLANATION_SENTENCES and n_words <= MAX_EXPLANATION_WORDS
    checks.append(_check("explanation_is_short", short,
                         f"Explanation: {n_sent} sentence(s), {n_words} words (limit {MAX_EXPLANATION_SENTENCES} and "
                         f"{MAX_EXPLANATION_WORDS})."))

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
the goals, the goal statuses (meets / likely / fails per goal and overall), the menu, the claims,
the status wording, the explanation length and the numbers in the text. Then judge what Python cannot:
- Does the order fit the user's goals, preferences and meal style sensibly?
- Does the wording match the status? Use exactly: "Meets your goals" / "Likely meets (protein
  could dip to 33 g)" / "Doesn't meet". A "likely" goal must never be called "met" or
  "guaranteed"; a goal that fails must be stated plainly.
- Is the explanation 1-2 short sentences, clear, without numbers or dishes that were not provided?
  (The page shows the numbers, ranges and prices separately; missing prices are shown there too.)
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


def verify_goal_extras(status: dict, suggestion: dict | None, items: list[dict], dishes, records: dict[str, dict],
                       goals: Goals) -> list[dict]:
    """Checks for the status shown on the page and the "Closing the gap" line, recomputed
    independently from the order: the per-goal and overall statuses and labels must match, every
    number they show must be a computed value, a "likely" goal's text must not call it met or
    guaranteed, and a suggested change (only when the order fails) must be one change to the order,
    on this menu, that gives every goal an acceptable status."""
    checks = []
    ev = evaluate(items, goals) if items else None
    problems = []
    if ev is None:
        problems.append("no order to check")
    else:
        got = {k: v["status"] for k, v in status.get("goals", {}).items()}
        want = {k: v["status"] for k, v in ev["goal_status"].items()}
        if got != want:
            problems.append(f"goal statuses {got} vs recomputed {want}")
        if status.get("order_status") != ev["order_status"]:
            problems.append(f"order status {status.get('order_status')} vs recomputed {ev['order_status']}")
        nutrition = {k: v for k, v in ev["goal_status"].items() if k in GOAL_WORD}
        if status.get("order_label") != order_label(ev["order_status"], nutrition, ev["low_confidence_dishes"]):
            problems.append(f"label '{status.get('order_label')}' vs recomputed '{ev['order_label']}'")
        allowed = _numbers_in(ev["totals"]) | _numbers_in(goals.model_dump()) | {float(ev["cost"] or 0)}
        if goals.budget and ev["cost"] is not None:
            allowed.add(round(abs(goals.budget - ev["cost"]), 2))
        texts = [status.get("order_label", "")] + [v.get("text", "") for v in status.get("goals", {}).values()]
        texts += [v.get("cautious_text") or "" for v in status.get("goals", {}).values()]
        bad_numbers = [raw for t in texts for raw in NUMBER.findall(t) if not _matches(float(raw.replace(",", "")), allowed)]
        if bad_numbers:
            problems.append(f"unknown numbers {bad_numbers}")
        for k, v in status.get("goals", {}).items():
            if v.get("status") == "likely" and (_unhedged(v.get("text", ""), GOAL_MET) or _unhedged(v.get("text", ""), GUARANTEE)):
                problems.append(f"the {GOAL_WORD.get(k, k)} text calls a likely goal met: '{v['text']}'")
        if _unhedged(status.get("order_label", ""), MEETS_GOALS) and ev["order_status"] != "meets":
            problems.append("label says the goals are met")
    checks.append(_check("goal_labels_match", not problems,
                         f"Status '{ev['order_label']}' and goal labels match the recomputed ranges." if not problems and ev else
                         "; ".join(problems)))

    if ev is not None and ev["order_status"] != "fails" and suggestion is not None:
        checks.append(_check("gap_suggestion_verified", False, "A 'Closing the gap' line is shown only when the order fails."))
        return checks
    if suggestion is None:
        if ev is not None and ev["order_status"] == "fails" and ev["unmet"] and gap_suggestion(items, dishes, records, goals) is not None:
            checks.append(_check("gap_suggestion_verified", False, "The order fails but no 'Closing the gap' line is shown."))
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
            ev2 = evaluate(new_items, goals)
            if not ev2["feasible"]:
                problems.append(f"suggested order still misses {ev2['unmet']}")
            if ev2["totals"] != suggestion["new_totals"] or ev2["cost"] != suggestion["new_cost"]:
                problems.append("suggested totals do not match the recomputed ones")
            if suggestion.get("new_status") != ev2["order_status"]:
                problems.append("suggested status does not match the recomputed one")
            if ev2["order_status"] == "likely" and _unhedged(suggestion["text"], GUARANTEE):
                problems.append("a 'likely' result is called guaranteed")
            allowed = (_numbers_in(ev2["totals"]) | _numbers_in(goals.model_dump()) | {float(ev2["cost"] or 0)}
                       | {float(suggestion["added_cost"] or 0)})
            bad = [raw for raw in NUMBER.findall(suggestion["text"]) if not _matches(float(raw.replace(",", "")), allowed)]
            if bad:
                problems.append(f"unknown numbers {bad}")
    checks.append(_check("gap_suggestion_verified", not problems,
                         "The suggested change was recomputed and reaches an acceptable status on every goal." if suggestion["found"] and not problems else
                         "No change suggested; the text uses only the goals." if not problems else "; ".join(problems)))
    return checks
