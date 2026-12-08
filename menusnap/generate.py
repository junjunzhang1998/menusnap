"""Step 4 (Generate): the LLM picks an order and explains it.

Mode A (generator only): the LLM sees the menu with per-dish estimates and must choose dishes,
portions and totals itself. Modes B and C: the LLM sees the optimizer's top orders, picks one and
explains it using only the computed numbers.
"""

import json

from menusnap.llm import Trace, structured
from menusnap.schemas import ClaimedTotals, Claims, GeneratorOutput, Goals, OrderLine

STATUS_WORDING = """Status wording (when you mention the status, use exactly these phrases):
- "Meets your goals": every goal holds even at the cautious end of its range.
- "Likely meets": the typical estimate meets every goal, but the cautious end of a range does not,
  e.g. "Likely meets (protein could dip to 33 g)". Never call a "likely" goal "met" or "guaranteed".
  An order that includes a dish with a rough (low-confidence) estimate is at best "Likely meets",
  even when every goal holds: say the dish's numbers are a rough estimate.
- "Doesn't meet": a goal fails; say which one and by how much (use trade_offs)."""

RULES = """Rules:
- Write in English, even if the menu is in Chinese. Refer to dishes by their English name only.
- explanation: 1-2 short sentences, under 50 words, on why this order fits. The page already shows
  every dish, the calorie, protein and cost numbers, their ranges, the status and the cautious-end
  caution (e.g. "could dip to 33 g"), so do not repeat them.
- summary: one sentence naming what to order. uncertainty_note: one short sentence (nutrition
  numbers are estimates from typical recipes and the portion profile in goals.portion_profile; the
  restaurant's real portions are unknown).
- Use only numbers that appear in the data you are given (totals, per-dish values, prices, goals,
  differences in trade_offs, goal_status). Write kcal and protein as ranges or as "about N" typical values.
- Never mention a dish that is not on this menu, and never invent a price or ingredient.
- If a price is missing, the budget cannot be confirmed: never say it is within budget.
- Use the dish ids given (d1, d2, ...) in `order`.
- claimed_totals: kcal_low/kcal_high/protein_low_g/protein_high_g/cost of YOUR order.
- claims: kcal_cap / protein_goal are that goal's status ("meets", "likely" or "fails"), or
  "no_goal" when it is not set; overall is the order's status; within_budget is yes, no,
  unconfirmed (a price is missing) or no_budget.
""" + STATUS_WORDING

SYSTEM_OPTIONS = """You are MenuSnap, a dining assistant for Asian restaurants. A Python optimizer has
already computed the best orders for the user's goals. Pick ONE option (option 1 unless the user's
preferences clearly favour another) and explain it in plain, friendly language.
- Order exactly the dishes and portions of the option you pick, and copy its numbers.
- Each option has order_status, order_label and goal_status (meets / likely / fails per goal),
  computed by Python: copy them into claims, never recompute them. The calorie cap is strict (it
  must hold at the high kcal estimate); the protein goal accepts "likely" (typical estimate meets
  it, low estimate may not). order_status is capped at "likely" when an ordered dish has a rough
  estimate (low_confidence_dishes), even if every goal_status is "meets": copy order_status as given.
- If status is "infeasible", no option meets every goal: say which goals are not met, using the
  trade_offs and why_infeasible text.
""" + RULES

SYSTEM_MENU_ONLY = """You are MenuSnap, a dining assistant for Asian restaurants. Choose what the user
should order from this menu for their goals. Each dish has nutrition estimates for one FULL
serving; a half portion is half of those numbers but costs the full price. Order at most 4 dishes,
each as "half" or "full".
- Goal status: a goal "meets" if it holds at the cautious end (HIGH kcal <= cap; LOW protein >=
  goal), is "likely" if only the typical estimate holds, and "fails" otherwise. The calorie cap is
  strict: a "likely" kcal cap counts as "fails". overall is the worst status of the goals, but at
  most "likely" if any dish you order has "confidence": "low" (a rough estimate).
- The budget is confirmed only if every ordered dish has a price.
- Respect the preferences (e.g. "no pork", "vegetarian") using each dish's `contains` list.
- Dishes with "estimate": null have no nutrition data: do not order them.
- Add up the totals of your order yourself.
""" + RULES


def _compact_option(opt: dict) -> dict:
    return {
        "rank": opt["rank"],
        "items": [{"dish_id": i["dish_id"], "name": i["name_en"] or i["name_original"], "portion": i["portion_label"],
                   "kcal": i["kcal"], "protein_g": i["protein_g"], "price": i["price"],
                   "full_order_grams": i["order_grams"], "eaten_grams": i["eaten_grams"]} for i in opt["items"]],
        "totals": opt["totals"],
        "cost": opt["cost"],
        "order_status": opt["order_status"],
        "order_label": opt["order_label"],
        "low_confidence_dishes": opt.get("low_confidence_dishes", []),
        "has_goals": opt["has_goals"],
        "goal_status": {k: {f: v[f] for f in ("status", "goal", "low", "typical", "high", "cautious_text") if f in v} | (
                            {"text": v["text"]} if "text" in v else {}) for k, v in opt["goal_status"].items()},
        "checks": opt["checks"],
        "unmet": opt["unmet"],
        "trade_offs": opt["trade_offs"],
        "matched_preferences": opt["matched_preferences"],
    }


def options_payload(goals: Goals, opt_result: dict, dish_names: dict[str, str]) -> dict:
    return {
        "goals": goals.model_dump(),
        "status": opt_result["status"],
        "options": [_compact_option(o) for o in opt_result["options"]],
        "why_infeasible": opt_result["diagnostics"].get("why_infeasible", []),
        "excluded_dishes": opt_result["excluded"],
        "preference_notes": opt_result["preferences"]["notes"],
    }


def menu_payload(goals: Goals, dishes, records: dict[str, dict]) -> dict:
    rows = []
    for d in dishes:
        est = records.get(d.id, {}).get("estimate")
        row = {"dish_id": d.id, "name": d.name_en or d.name_original, "original_name": d.name_original, "price": d.price}
        if est is None:
            row["estimate"] = None
        else:
            full = est["full_serving"]
            row["estimate"] = {
                "full_serving_kcal": {k: round(v) for k, v in full["kcal"].items()},
                "full_serving_protein_g": {k: round(v) for k, v in full["protein_g"].items()},
                "full_order_grams": {"low": full["grams"]["low"], "high": full["grams"]["high"]},
                "contains": est["contains"],
                "tags": est["tags"],
                "confidence": est.get("confidence", "high"),
            }
        rows.append(row)
    return {"goals": goals.model_dump(), "menu": rows}


def generate(llm, trace: Trace, mode: str, payload: dict, feedback: list[str] | None = None,
             previous: GeneratorOutput | None = None) -> GeneratorOutput:
    system = SYSTEM_MENU_ONLY if mode == "A" else SYSTEM_OPTIONS
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    if feedback and previous is not None:
        messages += [
            {"role": "assistant", "content": previous.model_dump_json()},
            {"role": "user", "content": "A checker found problems with that answer. Fix every one and answer again:\n- "
                                        + "\n- ".join(feedback)},
        ]
    stage = "generate" if not feedback else "revise"
    return structured(llm, trace, stage, messages, GeneratorOutput)


def plain_explanation(option: dict) -> str:
    """One or two sentences built from an optimizer option's computed status. Used by the fallback
    answer and as the explanation of an alternative swapped into the main card. It names no
    cautious-end numbers: the page shows those once, in the stat boxes."""
    status = option.get("order_status", "meets")
    if not option.get("has_goals", bool(option.get("goal_status"))):
        return "No goals were set, so this is the order that fits your preferences best under these estimates."
    if status == "meets":
        return "Meets your goals under these estimates, even at the cautious end of each range."
    if status == "likely" and option.get("capped_by_confidence"):
        names = " and ".join(option.get("low_confidence_dishes", []))
        return (f"Likely meets your goals: the estimates reach every goal, but {names} only has a rough "
                f"estimate, so the totals are less certain.")
    if status == "likely":
        likely = [("protein" if k == "min_protein_g" else "calories") for k, v in option.get("goal_status", {}).items()
                  if v.get("status") == "likely"]
        return (f"Likely meets your goals: the typical estimates reach every goal, but the cautious end of the "
                f"{' and '.join(likely) or 'nutrition'} range falls short.")
    return "Doesn't meet your goals: this is the closest order on this menu under these estimates."


def fallback_output(option: dict, status: str, goals: Goals) -> GeneratorOutput:
    """A deterministic answer built from the optimizer's top option. Used when the LLM's answer
    still fails the numeric checks after the allowed revisions."""
    t = option["totals"]
    # Accepts a full optimizer option or the compact one sent to the model.
    label = lambda i: i.get("portion_label") or i["portion"]  # noqa: E731
    name = lambda i: i.get("name_en") or i.get("name") or i.get("name_original")  # noqa: E731
    names = ", ".join(f"{label(i)} {name(i)}" for i in option["items"])
    budget = {"pass": "yes", "fail": "no", "unconfirmed": "unconfirmed", "n/a": "no_budget"}[option["checks"]["budget"]]
    gs = option.get("goal_status", {})
    claims = Claims(
        kcal_cap=gs["max_kcal"]["status"] if "max_kcal" in gs else "no_goal",
        protein_goal=gs["min_protein_g"]["status"] if "min_protein_g" in gs else "no_goal",
        within_budget=budget,
        overall=option["order_status"],
    )
    return GeneratorOutput(
        chosen_option=option["rank"],
        order=[OrderLine(dish_id=i["dish_id"], portion=label(i)) for i in option["items"]],
        claimed_totals=ClaimedTotals(kcal_low=t["kcal"]["low"], kcal_high=t["kcal"]["high"],
                                     protein_low_g=t["protein_g"]["low"], protein_high_g=t["protein_g"]["high"],
                                     cost=option["cost"]),
        claims=claims,
        summary=f"Order: {names}.",
        explanation=plain_explanation(option),
        uncertainty_note="All nutrition numbers are estimates from typical recipes (assumption - needs verification).",
    )
