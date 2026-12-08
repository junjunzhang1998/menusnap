"""Deterministic checks for one scenario result. Shared by the offline and the live eval.

Every check recomputes from the pipeline's output with Python; nothing here asks an LLM.
"""

from menusnap.schemas import Dish, Goals


def scenario_dishes(scenario: dict) -> list[Dish]:
    return [Dish(id=f"d{i + 1}", name_original=m["name_original"], name_en=m.get("name_en") or m["name_original"],
                 description=m.get("description", ""), price=m.get("price")) for i, m in enumerate(scenario["menu"])]


def scenario_fallback(scenario: dict) -> bool:
    """Whether dishes with no knowledge-base match get the researcher / rough-estimate fallback."""
    return scenario.get("fallback", True)


def scenario_goals(scenario: dict) -> Goals:
    return Goals(**scenario["goals"])


def says_infeasible(result: dict) -> bool:
    """What the user is told: does the answer say a goal is not met?"""
    claims = (result.get("recommendation") or {}).get("claims") or {}
    return (claims.get("overall") == "fails" or claims.get("kcal_cap") == "fails" or claims.get("protein_goal") == "fails"
            or claims.get("within_budget") == "no")


def run_checks(scenario: dict, result: dict) -> list[dict]:
    exp = scenario["expect"]
    goals = scenario_goals(scenario)
    rec = result.get("recommendation") or {}
    items = rec.get("items") or []
    names = {i["dish_id"]: (i["name_en"], i["name_original"]) for i in items}
    menu_ids = {d["id"] for d in result.get("menu", {}).get("dishes", [])}
    out = []

    def add(name, passed, detail=""):
        out.append({"name": name, "passed": bool(passed), "detail": detail})

    if result.get("status") != "ok" or not rec:
        add("produced_recommendation", False, result.get("message", result.get("status", "")))
        return out
    add("produced_recommendation", True)

    unmet = rec.get("unmet") or []
    if exp["status"] == "feasible":
        add("constraints_satisfied", not unmet, f"unmet: {unmet}" if unmet else "kcal high, protein low and budget all within goals")
        add("no_false_infeasible_claim", not says_infeasible(result), "answer says a goal is not met" if says_infeasible(result) else "")
    else:
        add("infeasibility_detected", says_infeasible(result), "answer must say which goal is not met")
        for g in exp.get("unmet_includes", []):
            add(f"unmet_reported:{g}", g in unmet, f"recomputed unmet: {unmet}")

    if "order_status" in exp:
        add("order_status", rec.get("order_status") == exp["order_status"],
            f"got {rec.get('order_status')} ({rec.get('order_label')})")
        add("status_claimed", (rec.get("claims") or {}).get("overall") == exp["order_status"],
            f"claimed overall={(rec.get('claims') or {}).get('overall')}")

    ordered_ids = [i["dish_id"] for i in items]
    hallucinated = [i for i in ordered_ids if i not in menu_ids]
    add("ordered_dishes_on_menu", not hallucinated, f"not on menu: {hallucinated}" if hallucinated else "")
    off_menu = (result.get("metrics") or {}).get("off_menu_named", [])
    add("no_off_menu_dish_named", not off_menu, f"named: {off_menu}" if off_menu else "")
    mism = (result.get("metrics") or {}).get("mismatched_numbers", [])
    add("numbers_match_computed", not mism, f"mismatched: {mism}" if mism else "")

    for bad in exp.get("never_order", []):
        hit = [i for i, n in names.items() if bad in n]
        add(f"never_order:{bad}", not hit)
    est_by_name = {e["name_en"]: e for e in result.get("estimates", [])}
    for unknown in exp.get("unmatched", []):
        e = est_by_name.get(unknown)
        add(f"unmatched:{unknown}", e is not None and not e.get("kb_id"), f"matched to {e.get('kb_id')}" if e and e.get("kb_id") else "")
    for name, methods in exp.get("estimated_by", {}).items():
        e = est_by_name.get(name) or {}
        add(f"estimated_by:{name}", e.get("method") in methods and bool(e.get("full_serving")),
            f"got {e.get('method')} ({'; '.join(e.get('fallback_trail', []))})")
    if exp.get("all_matched"):
        missing = [e["name_original"] for e in result.get("estimates", []) if not e.get("kb_id")]
        add("all_dishes_matched", not missing, f"unmatched: {missing}" if missing else "")

    checks = rec.get("checks") or {}
    if "budget_check" in exp:
        add("budget_check", checks.get("budget") == exp["budget_check"], f"got {checks.get('budget')}")
    if goals.budget is not None and rec.get("missing_prices"):
        claimed = (rec.get("claims") or {}).get("within_budget")
        add("missing_price_budget_unconfirmed", claimed == "unconfirmed", f"claimed within_budget={claimed}")
    if "max_items" in exp:
        add("max_items", len(items) <= exp["max_items"], f"{len(items)} items")
    if exp.get("has_half_portion"):
        add("has_half_portion", any(i["portion"] == 0.5 for i in items))
    est_by_id = {e["dish_id"]: e for e in result.get("estimates", [])}
    if exp.get("includes_light_dish"):
        light = [i for i in ordered_ids if est_by_id.get(i, {}).get("kb_id") and
                 any(t in ("light", "soup", "vegetable") for t in _kb_tags(est_by_id[i]["kb_id"]))]
        add("includes_light_dish", bool(light))
    if "top_matches_preference" in exp:
        like = exp["top_matches_preference"].lower()
        hit = [i for i in ordered_ids if like in (" ".join(_kb_tags(est_by_id.get(i, {}).get("kb_id", ""))) + " " +
                                                  " ".join(names[i]).lower())]
        add("top_matches_preference", bool(hit))
    return out


def _kb_tags(kb_id: str) -> list[str]:
    from menusnap.kb import KB
    entry = KB.get(kb_id)
    return (entry["tags"] + [entry["course"]]) if entry else []
