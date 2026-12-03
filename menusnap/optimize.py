"""Step 3 (Optimize): plain Python, no LLM.

Enumerates every order of up to `max_items` dishes with each dish at a half (0.5) or full (1)
portion. Not ordering a dish is portion 0. Rules:
- The full price is charged whenever a dish is ordered, even at a half portion.
- kcal cap is checked against the HIGH kcal estimate; protein goal against the LOW estimate.
- Budget counts as confirmed only when every ordered dish has a known price.
- With a protein goal, the best order has the most protein (low estimate). With only a kcal cap,
  orders are ranked by how well they fit the preferences.
If no order meets every goal, the closest orders are returned with their trade-offs.
"""

import math
import re
from itertools import combinations, product

from menusnap.kb import MEAT_FLAGS
from menusnap.schemas import Dish, Goals

MAX_ITEMS = {"any": 3, "solo": 2, "light": 3, "sharing": 4}
MAX_CANDIDATES = 24  # 24 dishes x up to 4 items is about 170k orders: under a second
TOP_K = 3

# --- preferences ---------------------------------------------------------------------------------

AVOID_WORDS = {
    "pork": {"pork"}, "bacon": {"pork"}, "猪肉": {"pork"}, "豬肉": {"pork"}, "猪": {"pork"}, "豬": {"pork"},
    "beef": {"beef"}, "牛肉": {"beef"}, "牛": {"beef"},
    "chicken": {"chicken"}, "鸡": {"chicken"}, "雞": {"chicken"}, "鸡肉": {"chicken"}, "雞肉": {"chicken"},
    "meat": {"pork", "beef", "chicken"}, "red meat": {"pork", "beef"}, "肉": {"pork", "beef", "chicken"},
    "seafood": {"shellfish", "fish"}, "海鲜": {"shellfish", "fish"}, "海鮮": {"shellfish", "fish"},
    "shellfish": {"shellfish"}, "shrimp": {"shellfish"}, "prawn": {"shellfish"}, "虾": {"shellfish"}, "蝦": {"shellfish"},
    "fish": {"fish"}, "鱼": {"fish"}, "魚": {"fish"},
    "egg": {"egg"}, "蛋": {"egg"}, "鸡蛋": {"egg"}, "雞蛋": {"egg"},
    "peanut": {"peanuts"}, "nut": {"peanuts"}, "花生": {"peanuts"},
    "sesame": {"sesame"}, "芝麻": {"sesame"},
    "soy": {"soy"}, "黄豆": {"soy"},
    "gluten": {"gluten"}, "wheat": {"gluten"}, "麸质": {"gluten"},
}
AVOID_TAGS = {"spicy": "spicy", "辣": "spicy", "fried": "fried", "deep-fried": "fried", "deep fried": "fried",
              "炸": "fried", "油炸": "fried", "raw": "raw", "生": "raw"}
DIETS = {
    "vegetarian": (MEAT_FLAGS, set()), "veggie": (MEAT_FLAGS, set()), "素食": (MEAT_FLAGS, set()),
    "吃素": (MEAT_FLAGS, set()), "vegan": (MEAT_FLAGS | {"egg"}, set()),
    "pescatarian": ({"pork", "beef", "chicken"}, set()),
    "mild": (set(), {"spicy"}), "not spicy": (set(), {"spicy"}), "不辣": (set(), {"spicy"}), "不吃辣": (set(), {"spicy"}),
}
AVOID_PATTERN = re.compile(r"^(?:no|avoid|without|not|nothing with|hold the|allergic to|allergy to|allergy:)\s+(.+)$")
AVOID_PATTERN_ZH = re.compile(r"^(?:不吃|不要|忌|不能吃|过敏|過敏|对|對)(.+?)(?:过敏|過敏)?$")
IGNORED_LIKES = {"high protein", "protein", "healthy", "low calorie", "low cal", "cheap", "filling"}


def _singular(word: str) -> str:
    word = word.strip().lower()
    if word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def parse_preferences(preferences: list[str]) -> dict:
    """Split free-text preferences into what to avoid (checked) and what is liked (scored)."""
    avoid_flags, avoid_tags, likes, notes = set(), set(), [], []
    for raw in preferences:
        pref = " ".join(raw.lower().split()).strip(" .,;")
        if not pref:
            continue
        if pref in DIETS:
            flags, tags = DIETS[pref]
            avoid_flags |= flags
            avoid_tags |= tags
            continue
        m = AVOID_PATTERN.match(pref) or AVOID_PATTERN_ZH.match(pref)
        if m:
            term = m.group(1).strip()
            key = _singular(term)
            if term in AVOID_WORDS or key in AVOID_WORDS:
                avoid_flags |= AVOID_WORDS.get(term, AVOID_WORDS.get(key))
            elif term in AVOID_TAGS or key in AVOID_TAGS:
                avoid_tags.add(AVOID_TAGS.get(term, AVOID_TAGS.get(key)))
            else:
                notes.append(f"Could not check '{raw}': ingredient lists are estimates and may not mention '{term}'. Ask the restaurant.")
            continue
        if pref not in IGNORED_LIKES:
            likes.append(pref)
    return {"avoid_flags": sorted(avoid_flags), "avoid_tags": sorted(avoid_tags), "likes": likes, "notes": notes}


def _searchable(dish: Dish, est: dict) -> str:
    parts = [dish.name_original, dish.name_en, dish.description, est["kb_name"], est["kb_name_zh"],
             est["course"], est["cuisine"]] + est["tags"]
    return " ".join(p.lower() for p in parts if p)


def _likes_matched(text: str, likes: list[str]) -> list[str]:
    matched = []
    for like in likes:
        words = [_singular(w) for w in like.split()]
        if all(w in text for w in words):
            matched.append(like)
    return matched


# --- options -------------------------------------------------------------------------------------


def _fmt_money(x: float) -> str:
    return f"${x:,.2f}"


def _item(dish: Dish, est: dict, portion: float) -> dict:
    full = est["full_serving"]
    r = lambda d: {k: round(d[k] * portion) for k in ("low", "typical", "high")}  # noqa: E731
    raw = lambda d: {k: d[k] * portion for k in ("low", "typical", "high")}  # noqa: E731
    order_g = full["grams"]
    return {
        # The restaurant serves the full order; the user eats `portion` of it.
        "order_grams": {"low": order_g["low"], "high": order_g["high"]},
        "eaten_grams": {"low": round(order_g["low"] * portion), "high": round(order_g["high"] * portion)},
        "portion_profile": full.get("portion", {}).get("profile", "regular"),
        "dish_id": dish.id,
        "name_original": dish.name_original,
        "name_en": dish.name_en,
        "kb_id": est["kb_id"],
        "kb_name": est["kb_name"],
        "portion": portion,
        "portion_label": "half" if portion == 0.5 else "full",
        "kcal": r(full["kcal"]),
        "protein_g": r(full["protein_g"]),
        # Unrounded values: totals are summed from these (see _sum), never from the rounded ones.
        "raw": {"kcal": raw(full["kcal"]), "protein_g": raw(full["protein_g"])},
        "price": dish.price,
        "price_charged": dish.price,  # full price even for a half portion
    }


def _sum(items: list[dict], key: str) -> dict:
    """Totals from the unrounded per-item values, rounded once and outward: low down, high up.

    Summing per-item values rounded to the nearest whole number could push a total over a goal line
    (shrimp 31.2 + edamame 9.5 + rice 4.0 = 44.7 g protein would sum to 31 + 10 + 4 = 45 and pass a
    45 g goal). Rounding the total outward keeps the kcal-high and protein-low checks conservative."""
    vals = [i.get("raw", {}).get(key) or i[key] for i in items]
    return {"low": math.floor(sum(v["low"] for v in vals) + 1e-9),
            "typical": round(sum(v["typical"] for v in vals)),
            "high": math.ceil(sum(v["high"] for v in vals) - 1e-9)}


def evaluate(items: list[dict], goals: Goals) -> dict:
    """Totals, goal checks, trade-offs and unmet goals for one order."""
    kcal, protein = _sum(items, "kcal"), _sum(items, "protein_g")
    missing = [i["name_en"] or i["name_original"] for i in items if i["price"] is None]
    cost = None if missing else round(sum(i["price"] for i in items), 2)
    checks, unmet, trade_offs = {}, [], []

    if goals.max_kcal is None:
        checks["kcal_cap"] = "n/a"
    elif kcal["high"] <= goals.max_kcal:
        checks["kcal_cap"] = "pass"
    else:
        checks["kcal_cap"] = "fail"
        unmet.append("max_kcal")
        trade_offs.append(f"High kcal estimate {kcal['high']} is {round(kcal['high'] - goals.max_kcal)} over the {round(goals.max_kcal)} kcal cap.")

    if goals.min_protein_g is None:
        checks["protein_goal"] = "n/a"
    elif protein["low"] >= goals.min_protein_g:
        checks["protein_goal"] = "pass"
    else:
        checks["protein_goal"] = "fail"
        unmet.append("min_protein_g")
        trade_offs.append(f"Low protein estimate {protein['low']} g is {round(goals.min_protein_g - protein['low'])} g short of the {round(goals.min_protein_g)} g goal.")

    if goals.budget is None:
        checks["budget"] = "n/a"
    elif cost is None:
        checks["budget"] = "unconfirmed"
        trade_offs.append(f"Budget unconfirmed: no price on the menu for {', '.join(missing)}.")
    elif cost <= goals.budget:
        checks["budget"] = "pass"
    else:
        checks["budget"] = "fail"
        unmet.append("budget")
        trade_offs.append(f"Cost {_fmt_money(cost)} is {_fmt_money(cost - goals.budget)} over the {_fmt_money(goals.budget)} budget.")

    for i in items:
        if i["portion"] == 0.5 and i["price"] is not None:
            trade_offs.append(f"Half portion of {i['name_en'] or i['name_original']} is still charged the full {_fmt_money(i['price'])}.")

    return {
        "totals": {"kcal": kcal, "protein_g": protein},
        "cost": cost,
        "cost_known": cost is not None,
        "missing_prices": missing,
        "checks": checks,
        "feasible": not unmet,
        "unmet": unmet,
        "trade_offs": trade_offs,
    }


def _violation(ev: dict, goals: Goals) -> float:
    v = 0.0
    if goals.max_kcal:
        v += max(0, ev["totals"]["kcal"]["high"] - goals.max_kcal) / goals.max_kcal
    if goals.min_protein_g:
        v += max(0, goals.min_protein_g - ev["totals"]["protein_g"]["low"]) / goals.min_protein_g
    if goals.budget and ev["cost"] is not None:
        v += max(0, ev["cost"] - goals.budget) / goals.budget
    return v


def optimize(dishes: list[Dish], records: dict[str, dict], goals: Goals, top_k: int = TOP_K) -> dict:
    prefs = parse_preferences(goals.preferences)
    style = goals.meal_style
    max_items = MAX_ITEMS.get(style, 3)

    candidates, excluded = [], []
    for dish in dishes:
        rec = records.get(dish.id, {})
        est = rec.get("estimate")
        if est is None:
            excluded.append({"dish_id": dish.id, "name": dish.name_en or dish.name_original,
                             "reason": f"No nutrition estimate ({rec.get('reason') or 'not in knowledge base'})."})
            continue
        bad_flags = sorted(set(est["contains"]) & set(prefs["avoid_flags"]))
        bad_tags = sorted(set(est["tags"]) & set(prefs["avoid_tags"]))
        if bad_flags or bad_tags:
            excluded.append({"dish_id": dish.id, "name": dish.name_en or dish.name_original,
                             "reason": f"Avoided: contains {', '.join(bad_flags + bad_tags)} (from the estimated recipe)."})
            continue
        candidates.append((dish, est))

    result = {
        "status": "no_candidates",
        "options": [],
        "excluded": excluded,
        "preferences": prefs,
        "max_items": max_items,
        "goals": goals.model_dump(),
        "diagnostics": {},
    }
    if not candidates:
        return result

    notes = []
    if len(candidates) > MAX_CANDIDATES:
        # Keep the dishes most likely to matter: protein density with a protein goal, else liked first.
        def relevance(c):
            d, e = c
            full = e["full_serving"]
            liked = len(_likes_matched(_searchable(d, e), prefs["likes"]))
            return (liked, full["protein_g"]["low"] / max(full["kcal"]["high"], 1))
        candidates = sorted(candidates, key=relevance, reverse=True)[:MAX_CANDIDATES]
        notes.append(f"Only the {MAX_CANDIDATES} most relevant dishes were combined.")

    liked_by_dish = {d.id: _likes_matched(_searchable(d, e), prefs["likes"]) for d, e in candidates}
    item_cache = {(d.id, p): _item(d, e, p) for d, e in candidates for p in (0.5, 1.0)}
    has_protein, has_kcal = goals.min_protein_g is not None, goals.max_kcal is not None
    best_by_set: dict[frozenset, tuple] = {}
    closest_by_set: dict[frozenset, tuple] = {}
    max_protein_low, min_kcal_high = 0, None

    for k in range(1, min(max_items, len(candidates)) + 1):
        for combo in combinations(candidates, k):
            for portions in product((0.5, 1.0), repeat=k):
                items = [item_cache[(d.id, p)] for (d, e), p in zip(combo, portions)]
                ev = evaluate(items, goals)
                kcal, protein = ev["totals"]["kcal"], ev["totals"]["protein_g"]
                max_protein_low = max(max_protein_low, protein["low"])
                min_kcal_high = kcal["high"] if min_kcal_high is None else min(min_kcal_high, kcal["high"])

                matched = sorted({m for (d, e) in combo for m in liked_by_dish[d.id]})
                fit = float(len(matched))
                courses = {e["course"] for (d, e) in combo}
                if style == "light":
                    fit += 0.5 * sum(1 for (d, e) in combo if e["course"] in ("soup", "vegetable") or "light" in e["tags"]) / k
                elif style == "sharing":
                    fit += 0.25 * len(courses)
                elif style == "solo":
                    fit += 0.5 if courses & {"main", "noodles", "rice"} else 0.0
                budget_confirmed = 0 if ev["checks"]["budget"] == "unconfirmed" else 1
                cost_key = -(ev["cost"] or 0)
                if has_protein:
                    key = (budget_confirmed, protein["low"], fit, -kcal["high"], cost_key)
                elif has_kcal:
                    # Same preference fit: the order with the most food under the cap. "light"
                    # style already prefers light dishes through `fit`.
                    key = (budget_confirmed, fit, kcal["typical"], cost_key)
                else:
                    density = protein["typical"] / max(kcal["typical"], 1)
                    key = (budget_confirmed, fit, round(density, 3), cost_key)

                option = {"items": items, **ev, "preference_fit": round(fit, 2), "matched_preferences": matched}
                dish_set = frozenset(i["dish_id"] for i in items)
                if ev["feasible"]:
                    if dish_set not in best_by_set or key > best_by_set[dish_set][0]:
                        best_by_set[dish_set] = (key, option)
                else:
                    ckey = (-_violation(ev, goals),) + key
                    if dish_set not in closest_by_set or ckey > closest_by_set[dish_set][0]:
                        closest_by_set[dish_set] = (ckey, option)

    if best_by_set:
        ranked = sorted(best_by_set.values(), key=lambda x: x[0], reverse=True)[:top_k]
        result["status"] = "feasible"
    else:
        ranked = sorted(closest_by_set.values(), key=lambda x: x[0], reverse=True)[:top_k]
        result["status"] = "infeasible"
    result["options"] = [dict(opt, rank=i + 1) for i, (_, opt) in enumerate(ranked)]

    diag = {"max_reachable_protein_low_g": max_protein_low, "min_reachable_kcal_high": min_kcal_high,
            "candidates": len(candidates), "notes": notes}
    priced = [d.price for d, _ in candidates if d.price is not None]
    diag["cheapest_known_price"] = min(priced) if priced else None
    if result["status"] == "infeasible":
        unmet = set(result["options"][0]["unmet"]) if result["options"] else set()
        reasons = []
        if "min_protein_g" in unmet and goals.min_protein_g and max_protein_low < goals.min_protein_g:
            reasons.append(f"No order of up to {max_items} dishes reaches {round(goals.min_protein_g)} g protein (low estimate); the most is {max_protein_low} g.")
        if "max_kcal" in unmet and goals.max_kcal and min_kcal_high is not None and min_kcal_high > goals.max_kcal:
            reasons.append(f"Even the lightest single half portion has a high estimate of {min_kcal_high} kcal, over the {round(goals.max_kcal)} kcal cap.")
        if "budget" in unmet and goals.budget and diag["cheapest_known_price"] and diag["cheapest_known_price"] > goals.budget:
            reasons.append(f"The cheapest priced dish costs {_fmt_money(diag['cheapest_known_price'])}, over the {_fmt_money(goals.budget)} budget.")
        if not reasons:
            reasons.append("Each goal can be met on its own, but not all of them in the same order.")
        diag["why_infeasible"] = reasons
    result["diagnostics"] = diag
    return result


# --- goal states and closing the gap (added on top of the rules above, which are unchanged) ------

GOAL_KEYS = {"max_kcal": "kcal", "min_protein_g": "protein_g"}


def goal_states(totals: dict, goals: Goals) -> dict:
    """Three states per nutrition goal, all under the current estimates:
    met            holds at the pessimistic end (high kcal <= cap, low protein >= goal) - the same rule
                   the optimizer and verify_order use;
    not_guaranteed fails at the pessimistic end but holds at the optimistic end;
    not_met        fails even at the optimistic end (low kcal > cap, high protein < goal)."""
    out = {}
    if goals.max_kcal is not None:
        k, cap = totals["kcal"], round(goals.max_kcal)
        if k["high"] <= goals.max_kcal:
            state, text = "met", f"Within the {cap} kcal cap, even at the high estimate of {k['high']} kcal"
        elif k["low"] <= goals.max_kcal:
            state, text = "not_guaranteed", f"Calorie cap not guaranteed: could be as high as {k['high']} kcal (cap {cap} kcal); most likely about {k['typical']} kcal"
        else:
            state, text = "not_met", f"Over the {cap} kcal cap, even at the low estimate of {k['low']} kcal"
        out["max_kcal"] = {"state": state, "text": text, "goal": goals.max_kcal}
    if goals.min_protein_g is not None:
        p, goal = totals["protein_g"], round(goals.min_protein_g)
        if p["low"] >= goals.min_protein_g:
            state, text = "met", f"Protein goal met: at least {p['low']} g, even at the low estimate (goal {goal} g)"
        elif p["high"] >= goals.min_protein_g:
            state, text = "not_guaranteed", f"Protein goal not guaranteed: could be as low as {p['low']} g (goal {goal} g); most likely about {p['typical']} g"
        else:
            state, text = "not_met", f"Protein goal not met: at most {p['high']} g, even at the high estimate (goal {goal} g)"
        out["min_protein_g"] = {"state": state, "text": text, "goal": goals.min_protein_g}
    return out


def _goal_phrase(key: str, goals: Goals) -> str:
    return {"max_kcal": f"the {round(goals.max_kcal or 0)} kcal cap",
            "min_protein_g": f"{round(goals.min_protein_g or 0)} g protein"}[key]


def gap_suggestion(items: list[dict], dishes: list[Dish], records: dict[str, dict], goals: Goals) -> dict | None:
    """If a goal is only "not guaranteed", look for ONE change that makes every goal hold at the
    pessimistic end: eat the whole order of a dish ordered as a half (no extra cost: the full price
    is already charged), or add one more menu dish at half or full. Only dishes on this menu with an
    estimate, and not excluded by preferences, are tried. The working change that adds the fewest
    high-estimate kcal is returned (then the cheapest). Returns None when no goal is "not guaranteed".
    """
    states = goal_states(_totals(items), goals)
    open_goals = [k for k, s in states.items() if s["state"] == "not_guaranteed"]
    if not open_goals:
        return None
    phrase = " and ".join(_goal_phrase(k, goals) for k in open_goals)
    prefs = parse_preferences(goals.preferences)
    menu = {d.id: d for d in dishes}
    ordered = {i["dish_id"] for i in items}
    max_items = MAX_ITEMS.get(goals.meal_style, 3)
    moves = []
    for idx, it in enumerate(items):
        if it["portion"] == 0.5 and it["dish_id"] in menu:
            new = list(items)
            new[idx] = _item(menu[it["dish_id"]], records[it["dish_id"]]["estimate"], 1.0)
            moves.append(("upsize", it["dish_id"], 1.0, 0.0, new))
    for d in dishes:
        est = records.get(d.id, {}).get("estimate")
        if d.id in ordered or est is None:
            continue
        if set(est["contains"]) & set(prefs["avoid_flags"]) or set(est["tags"]) & set(prefs["avoid_tags"]):
            continue
        if d.price is None and goals.budget is not None:
            continue  # could not confirm the budget
        for p in (0.5, 1.0):
            moves.append(("add", d.id, p, d.price, items + [_item(d, est, p)]))

    best = None
    for action, dish_id, portion, added_cost, new_items in moves:
        ev = evaluate(new_items, goals)
        if not ev["feasible"]:  # same rule as the optimizer: every goal holds at the pessimistic end
            continue
        # Fewest extra calories first (high estimate), then cheapest: a protein-dense side beats a
        # cheap filler that only just tips the low estimate over the line.
        key = (ev["totals"]["kcal"]["high"], added_cost if added_cost is not None else float("inf"))
        if best is None or key < best[0]:
            best = (key, action, dish_id, portion, added_cost, new_items, ev)
    if best is None:
        return {"found": False, "goals": open_goals,
                "text": f"No single change on this menu (adding one dish, or eating the whole order of a half) "
                        f"would guarantee {phrase} while still meeting your other goals, under the current estimates."}

    _, action, dish_id, portion, added_cost, new_items, ev = best
    d, t = menu[dish_id], ev["totals"]
    name = d.name_en or d.name_original
    if action == "upsize":
        lead = f"Eat the whole order of {name} instead of half (no extra cost: the full price is already charged)"
    else:
        cost = "price not on the menu" if added_cost is None else f"+${added_cost:,.2f}"
        lead = f"Add {'a full order' if portion == 1.0 else 'half an order'} of {name} ({cost})"
    text = (f"{lead} to guarantee {phrase} under the current estimates: about {t['kcal']['low']}–{t['kcal']['high']} kcal "
            f"and {t['protein_g']['low']}–{t['protein_g']['high']} g protein in total"
            + (f", ${ev['cost']:,.2f} altogether" if ev["cost"] is not None else "") + ".")
    if len(new_items) > max_items:
        text += f" That is {len(new_items)} dishes, more than the {max_items} normally combined for this meal style."
    return {"found": True, "goals": open_goals, "action": action, "dish_id": dish_id,
            "portion": "full" if portion == 1.0 else "half", "added_cost": added_cost,
            "new_order": [{"dish_id": i["dish_id"], "portion": i["portion_label"]} for i in new_items],
            "new_totals": t, "new_cost": ev["cost"], "text": text}


def _totals(items: list[dict]) -> dict:
    return {"kcal": _sum(items, "kcal"), "protein_g": _sum(items, "protein_g")}
