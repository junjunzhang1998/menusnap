"""Step 4 (Generate): the LLM picks an order and explains it.

Mode A (generator only): the LLM sees the menu with per-dish estimates and must choose dishes,
portions and totals itself. Modes B and C: the LLM sees the optimizer's top orders, picks one and
explains it using only the computed numbers.
"""

import json

from menusnap.llm import Trace, structured
from menusnap.schemas import ClaimedTotals, Claims, GeneratorOutput, Goals, OrderLine

RULES = """Rules:
- Write in English, even if the menu is in Chinese. Refer to dishes by their English name only.
- Use only numbers that appear in the data you are given (totals, per-dish values, prices, goals,
  differences in trade_offs). Write kcal and protein as ranges, e.g. "520-780 kcal".
- Never mention a dish that is not on this menu, and never invent a price or ingredient.
- Every nutrition number is an estimate ("assumption - needs verification"); say so briefly.
- If a price is missing, the budget cannot be confirmed: say which dish has no price.
- A half portion is still charged the full price.
- All numbers assume the portion profile in goals.portion_profile (the assumed full-order weight
  is in full_order_grams). Say the goals are met "under these estimates"; the restaurant's real
  portions and nutrition are unknown.
- If the goals cannot all be met, say plainly which goal is not met and by how much. A goal that
  fails only at the pessimistic end (e.g. protein low estimate below the goal, high estimate above
  it) is "not guaranteed under these estimates", not missed for certain.
- Use the dish ids given (d1, d2, ...) in `order`.
- claimed_totals: kcal_low/kcal_high/protein_low_g/protein_high_g/cost of YOUR order.
- claims: meets_kcal_cap / meets_protein_goal are true or false when that goal is set, null when
  it is not; within_budget is yes, no, unconfirmed (a price is missing) or no_budget."""

SYSTEM_OPTIONS = """You are MenuSnap, a dining assistant for Asian restaurants. A Python optimizer has
already computed the best orders for the user's goals. Pick ONE option (option 1 unless the user's
preferences clearly favour another) and explain it in plain, friendly language.
- Order exactly the dishes and portions of the option you pick, and copy its numbers.
- The kcal cap was checked against the HIGH kcal estimate and the protein goal against the LOW
  protein estimate. Mention alternatives briefly if they trade something useful.
- If status is "infeasible", none of the options meets every goal: say which goals are not met,
  using the trade_offs and why_infeasible text.
""" + RULES

SYSTEM_MENU_ONLY = """You are MenuSnap, a dining assistant for Asian restaurants. Choose what the user
should order from this menu for their goals. Each dish has nutrition estimates for one FULL
serving; a half portion is half of those numbers but costs the full price. Order at most 4 dishes,
each as "half" or "full".
- The kcal cap must hold for the HIGH kcal estimate; the protein goal for the LOW protein estimate.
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


def fallback_output(option: dict, status: str, goals: Goals) -> GeneratorOutput:
    """A deterministic answer built from the optimizer's top option. Used when the LLM's answer
    still fails the numeric checks after the allowed revisions."""
    t = option["totals"]
    # Accepts a full optimizer option or the compact one sent to the model.
    label = lambda i: i.get("portion_label") or i["portion"]  # noqa: E731
    name = lambda i: i.get("name_en") or i.get("name") or i.get("name_original")  # noqa: E731
    names = ", ".join(f"{label(i)} {name(i)}" for i in option["items"])
    budget = {"pass": "yes", "fail": "no", "unconfirmed": "unconfirmed", "n/a": "no_budget"}[option["checks"]["budget"]]
    claims = Claims(
        meets_kcal_cap=None if goals.max_kcal is None else option["checks"]["kcal_cap"] == "pass",
        meets_protein_goal=None if goals.min_protein_g is None else option["checks"]["protein_goal"] == "pass",
        within_budget=budget,
    )
    parts = [f"Estimated {t['kcal']['low']}-{t['kcal']['high']} kcal and {t['protein_g']['low']}-{t['protein_g']['high']} g protein."]
    if option["cost"] is not None:
        parts.append(f"Cost ${option['cost']:.2f}.")
    if status == "infeasible":
        parts.append("This is the closest order; it does not meet every goal.")
    parts += option["trade_offs"]
    return GeneratorOutput(
        chosen_option=option["rank"],
        order=[OrderLine(dish_id=i["dish_id"], portion=label(i)) for i in option["items"]],
        claimed_totals=ClaimedTotals(kcal_low=t["kcal"]["low"], kcal_high=t["kcal"]["high"],
                                     protein_low_g=t["protein_g"]["low"], protein_high_g=t["protein_g"]["high"],
                                     cost=option["cost"]),
        claims=claims,
        summary=f"Order: {names}.",
        explanation=" ".join(parts),
        uncertainty_note="All nutrition numbers are estimates from typical recipes (assumption - needs verification).",
    )
