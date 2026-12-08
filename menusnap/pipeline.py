"""The MenuSnap pipeline: parse -> estimate -> optimize -> generate -> verify, in three modes.

A = generator only (LLM picks from the menu with per-dish estimates)
B = optimizer + generator
C = optimizer + generator + critic (verify_order tool + LLM review, up to 2 revisions)

verify_order also runs in modes A and B, but only to measure them: its result never changes
their answer. The numbers shown to the user are always recomputed by Python from the order.
"""

import re
import time

from menusnap.estimate import match_and_estimate
from menusnap.fallback import fill_missing
from menusnap.generate import fallback_output, generate, menu_payload, options_payload, plain_explanation
from menusnap.llm import LLMError, Trace
from menusnap.optimize import gap_suggestion, optimize
from menusnap.parse import needs_clarification, parse_menu
from menusnap.schemas import Dish, Goals
from menusnap.verify import critic_review, verify_goal_extras, verify_order

MAX_REVISIONS = 2


class Timer:
    def __init__(self, trace: Trace, stage: str):
        self.trace, self.stage = trace, stage

    def __enter__(self):
        self.start = time.perf_counter()

    def __exit__(self, *exc):
        self.trace.add_stage_time(self.stage, time.perf_counter() - self.start)


def merge_goals(form: Goals, from_text) -> tuple[Goals, list[str]]:
    """Form fields win; a goal written only in the menu text fills an empty field."""
    notes = []
    data = form.model_dump()
    if from_text is not None:
        for key in ("max_kcal", "min_protein_g", "budget"):
            value = getattr(from_text, key)
            if data[key] is None and value is not None:
                data[key] = value
                notes.append(f"Used {key} = {value:g} from your text.")
        extra = [p for p in from_text.preferences if p and p.lower() not in {x.lower() for x in data["preferences"]}]
        if extra:
            data["preferences"] = data["preferences"] + extra
            notes.append(f"Added preferences from your text: {', '.join(extra)}.")
    return Goals(**data), notes


SMALL_WORDS = {"and", "with", "of", "in"}
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def english_names(dishes: list[Dish], records: dict) -> list[Dish]:
    """Keep the UI and the answer in English: a dish whose English name is still in Chinese (or
    Japanese/Korean) gets the matched knowledge-base dish's English name. The original name is kept."""
    out = []
    for d in dishes:
        est = records.get(d.id, {}).get("estimate")
        if est and (not d.name_en or _CJK.search(d.name_en)):
            words = est["kb_name"].split()
            title = " ".join(w if (i and w in SMALL_WORDS) else w[:1].upper() + w[1:] for i, w in enumerate(words))
            d = d.model_copy(update={"name_en": title})
        out.append(d)
    return out


def _estimates_view(dishes: list[Dish], records: dict) -> list[dict]:
    rows = []
    for d in dishes:
        rec = records.get(d.id, {})
        est = rec.get("estimate")
        row = {"dish_id": d.id, "name_original": d.name_original, "name_en": d.name_en, "price": d.price,
               "method": rec.get("method"), "caveat": rec.get("caveat", ""), "candidates": rec.get("candidates", []),
               "reason": rec.get("reason", ""), "fallback_trail": rec.get("fallback_trail", [])}
        if est:
            full = est["full_serving"]
            row.update({
                "kb_id": est["kb_id"], "kb_name": est["kb_name"], "kb_name_zh": est["kb_name_zh"],
                "contains": est["contains"], "vegetarian": est["vegetarian"],
                "confidence": est.get("confidence", "high"), "sources": est.get("sources", []),
                "full_serving": {"kcal": {k: round(v) for k, v in full["kcal"].items()},
                                 "protein_g": {k: round(v) for k, v in full["protein_g"].items()},
                                 "grams": full["grams"]},
                "portion": full["portion"],
                "assumptions": full["assumptions"], "basis": full["basis"], "label": full["label"],
            })
        rows.append(row)
    return rows


def _recommendation(output, report: dict, opt_result: dict | None) -> dict:
    rec = report["recomputed"] or {}
    alternatives = []
    if opt_result:
        chosen = sorted((l.dish_id, l.portion) for l in output.order)
        for o in opt_result["options"]:
            if sorted((i["dish_id"], i["portion_label"]) for i in o["items"]) != chosen:
                # Python's own one-line explanation, shown if the user swaps this option into the main card.
                alternatives.append(dict(o, explanation=plain_explanation(o)))
    return {
        "items": report["items"],
        "totals": rec.get("totals"),
        "cost": rec.get("cost"),
        "cost_known": rec.get("cost_known"),
        "missing_prices": rec.get("missing_prices", []),
        "checks": rec.get("checks"),
        "order_status": rec.get("order_status"),
        "order_label": rec.get("order_label"),
        "low_confidence_dishes": rec.get("low_confidence_dishes", []),
        "capped_by_confidence": rec.get("capped_by_confidence", False),
        "has_goals": rec.get("has_goals"),
        "goal_status": rec.get("goal_status", {}),
        "unmet": rec.get("unmet", []),
        "trade_offs": rec.get("trade_offs", []),
        "summary": output.summary,
        "explanation": output.explanation,
        "uncertainty_note": output.uncertainty_note,
        "claims": output.claims.model_dump(),
        "claimed_totals": output.claimed_totals.model_dump(),
        "chosen_option": output.chosen_option,
        "alternatives": alternatives,
    }


def run(llm, embedder, goals: Goals, mode: str = "C", text: str | None = None, image: bytes | None = None,
        mime: str = "image/png", dishes: list[Dish] | None = None, retrieval_mode: str = "hybrid",
        fallback: bool = True) -> dict:
    """Run the whole pipeline. Pass `dishes` to skip parsing (used by the eval).

    fallback: estimate dishes with no knowledge-base match (recipe researcher, then a rough LLM
    estimate; menusnap/fallback.py). With False they are left out, as before."""
    mode = mode.upper()
    if mode not in ("A", "B", "C"):
        raise ValueError("mode must be A, B or C")
    trace = Trace()
    started = time.perf_counter()
    result: dict = {"mode": mode, "status": "ok", "warnings": []}

    # 1. Parse
    menu_info = {"source": "given"}
    if dishes is None:
        with Timer(trace, "parse"):
            try:
                dishes, parsed, warnings = parse_menu(llm, trace, text=text, image=image, mime=mime)
                menu_info = {"source": "image" if image else "text", "currency": parsed.currency,
                             "legible": parsed.legible, "issues": parsed.issues}
                ask = needs_clarification(parsed, dishes)
                if ask and image and text:
                    # Photo unreadable but the user also typed dishes: fall back to the text.
                    dishes, parsed, warnings = parse_menu(llm, trace, text=text)
                    menu_info = {"source": "text (photo unreadable)", "currency": parsed.currency,
                                 "legible": parsed.legible, "issues": parsed.issues}
                    warnings.append("The photo was hard to read, so I used the dishes you typed.")
                    ask = needs_clarification(parsed, dishes)
            except LLMError as e:
                return {**result, "status": "error", "message": f"Could not read the menu: {e}", "trace": trace.summary()}
        result["warnings"] += warnings
        if ask:
            return {**result, "status": "needs_input", "message": ask, "menu": {**menu_info, "dishes": [d.model_dump() for d in dishes]},
                    "trace": trace.summary()}
        goals, notes = merge_goals(goals, parsed.goals)
        result["warnings"] += notes
    result["menu"] = {**menu_info, "dishes": [d.model_dump() for d in dishes]}
    result["goals"] = goals.model_dump()

    # 2. Estimate
    with Timer(trace, "estimate"):
        records = match_and_estimate(dishes, llm, embedder, trace, retrieval_mode=retrieval_mode,
                                     portion_profile=goals.portion_profile)
    if fallback:
        with Timer(trace, "fallback"):
            result["fallback"] = fill_missing(dishes, records, llm, trace, portion_profile=goals.portion_profile)
    dishes = english_names(dishes, records)
    result["menu"]["dishes"] = [d.model_dump() for d in dishes]
    result["estimates"] = _estimates_view(dishes, records)

    # 3. Optimize (B, C)
    opt_result = None
    if mode in ("B", "C"):
        with Timer(trace, "optimize"):
            opt_result = optimize(dishes, records, goals)
        result["optimizer"] = opt_result
        if opt_result["status"] == "no_candidates":
            result.update(status="no_options", message="None of the dishes could be estimated or all were excluded by your preferences.",
                          trace=trace.summary())
            result["trace"]["total_seconds"] = round(time.perf_counter() - started, 3)
            return result

    # 4. Generate
    if mode == "A":
        payload = menu_payload(goals, dishes, records)
        options = None
    else:
        payload = options_payload(goals, opt_result, {d.id: d.name_en for d in dishes})
        options = opt_result["options"]
    critic = {"enabled": mode == "C", "revisions": 0, "rounds": [], "accepted": None, "fallback_used": False}
    try:
        with Timer(trace, "generate"):
            output = generate(llm, trace, mode, payload)
    except LLMError as e:
        if mode == "A":
            return {**result, "status": "error", "message": str(e), "trace": trace.summary()}
        output = fallback_output(opt_result["options"][0], opt_result["status"], goals)
        critic["fallback_used"] = True
        result["warnings"].append("The model call failed, so this is a plain summary of the optimizer's best order.")

    # 5. Verify
    with Timer(trace, "verify"):
        if mode == "C" and not critic["fallback_used"]:
            for round_no in range(MAX_REVISIONS + 1):
                report, verdict, tool_info = critic_review(llm, trace, output, dishes, records, goals, payload, options)
                critic["rounds"].append({"round": round_no, "passed": report["passed"], "approve": verdict.approve,
                                         "issues": verdict.issues, "failed_checks": [c for c in report["checks"] if not c["passed"]],
                                         "tool": tool_info})
                if report["passed"] and verdict.approve:
                    critic["accepted"] = True
                    break
                if round_no == MAX_REVISIONS:
                    break
                feedback = [f"{c['name']}: {c['detail']}" for c in report["checks"] if not c["passed"]] + verdict.issues
                if verdict.revision_instructions:
                    feedback.append(verdict.revision_instructions)
                try:
                    output = generate(llm, trace, mode, payload, feedback=feedback, previous=output)
                    critic["revisions"] += 1
                except LLMError:
                    break
            final = verify_order(output, dishes, records, goals, payload, options)
            if not final["passed"]:
                # Numeric checks still fail: never show the LLM's numbers. Use the optimizer's top option.
                output = fallback_output(opt_result["options"][0], opt_result["status"], goals)
                final = verify_order(output, dishes, records, goals, payload, options)
                critic["fallback_used"] = True
                critic["accepted"] = final["passed"]
                result["warnings"].append("The explanation failed the number checks after 2 revisions, so a plain summary is shown.")
            elif critic["accepted"] is None:
                critic["accepted"] = True
                critic["note"] = "Numeric checks passed; the LLM critic still had comments (shown as warnings)."
                result["warnings"] += [f"Critic: {i}" for i in critic["rounds"][-1]["issues"]]
        else:
            final = verify_order(output, dishes, records, goals, payload, options)
            critic["measured_only"] = True  # A and B: reported, never used to change the answer
    # The status shown on the page (meets / likely / fails) and, only when the order fails, one
    # "close the gap" change: both computed in Python from the final order and checked
    # independently before they are shown.
    suggestion, extra = None, []
    if final["items"]:
        ev = final["recomputed"]
        status = {"order_status": ev["order_status"], "order_label": ev["order_label"], "goals": ev["goal_status"]}
        suggestion = gap_suggestion(final["items"], dishes, records, goals)
        extra = verify_goal_extras(status, suggestion, final["items"], dishes, records, goals)
        if suggestion is not None and not all(c["passed"] for c in extra):
            result["warnings"].append("A suggested change failed its checks and is not shown.")
            suggestion = None
            extra = [c for c in verify_goal_extras(status, None, final["items"], dishes, records, goals)
                     if c["name"] != "gap_suggestion_verified"]
    critic["checks"] = final["checks"] + extra
    critic["passed"] = final["passed"] and all(c["passed"] for c in extra)
    result["critic"] = critic
    result["recommendation"] = _recommendation(output, final, opt_result)
    result["recommendation"]["gap_suggestion"] = suggestion
    result["status_detail"] = opt_result["status"] if opt_result else ("infeasible" if final["recomputed"] and final["recomputed"]["unmet"] else "unchecked")
    result["metrics"] = {
        "hallucinated_dish_ids": final["hallucinated_dish_ids"],
        "off_menu_named": final["off_menu_named"],
        "mismatched_numbers": final["mismatched_numbers"],
    }
    result["trace"] = trace.summary()
    result["trace"]["total_seconds"] = round(time.perf_counter() - started, 3)
    return result
