"""Step 3 (Optimize): plain Python, no LLM.

Enumerates every order of up to `max_items` dishes with each dish at a half (0.5) or full (1)
portion. Not ordering a dish is portion 0. Rules:
- The full price is charged whenever a dish is ordered, even at a half portion.
- Each nutrition goal gets a status under the current estimates (see goal_status):
    meets   the typical estimate AND the cautious end pass (high kcal <= cap; low protein >= goal)
    likely  the typical estimate passes, the cautious end does not
    fails   the typical estimate fails
  The order's status is the worst of its goals (meets > likely > fails). It is capped at likely
  when any ordered dish has a low-confidence estimate (a plain LLM guess, menusnap/fallback.py):
  a guess can't back "Meets your goals". Medium (researched) and high (knowledge base) are not capped.
- Strictness per goal is set in GOAL_STRICTNESS (config only): a "strict" goal treats likely as
  fails; a "typical" goal accepts likely. Calorie cap: strict. Protein: typical.
- Avoid-preferences and the budget rule are unchanged: avoided dishes are never candidates, a
  budget is confirmed only when every ordered dish has a known price, and a known cost over the
  budget fails.
- Ranking: order status first, then (budget confirmed before unconfirmed) the margin on the typical
  values (the smaller of kcal headroom under the cap and protein over the goal, each relative to
  its goal), then preference fit, then cost. With only a kcal cap, orders are ranked by preference
  fit and then the most food under the cap (pure headroom would pick the smallest possible order).
"infeasible" only when no order reaches an acceptable status on every goal; then the closest orders
(fewest failed strict goals, then fewest failed goals, then the typical margin) are returned with
their trade-offs.
"""

import math
import re
from functools import cmp_to_key
from itertools import combinations, product

from menusnap.kb import MEAT_FLAGS
from menusnap.schemas import Dish, Goals

MAX_ITEMS = {"any": 3, "solo": 2, "light": 3, "sharing": 4}
CLEARLY_BETTER = 0.10  # see _prefer_cheaper: margin gain (share of the goal) that justifies a pricier order
MAX_CANDIDATES = 24  # 24 dishes x up to 4 items is about 170k orders: under a second
TOP_K = 3

# Strictness per nutrition goal (config only, no front-end toggle).
#   "strict":  the goal must hold at the cautious end of the range; "likely" counts as "fails".
#   "typical": the typical estimate is enough; "likely" is acceptable.
GOAL_STRICTNESS = {"max_kcal": "strict", "min_protein_g": "typical"}
STATUS_RANK = {"fails": 0, "likely": 1, "meets": 2}
ORDER_LABEL = {"meets": "Meets your goals", "likely": "Likely meets", "fails": "Doesn't meet"}
# Estimates at this confidence cap the order status at "likely" (see evaluate).
LOW_CONFIDENCE = "low"

# --- preferences ---------------------------------------------------------------------------------

AVOID_WORDS = {
    "pork": {"pork"}, "bacon": {"pork"}, "猪肉": {"pork"}, "豬肉": {"pork"}, "猪": {"pork"}, "豬": {"pork"},
    "beef": {"beef"}, "牛肉": {"beef"}, "牛": {"beef"},
    "chicken": {"chicken"}, "鸡": {"chicken"}, "雞": {"chicken"}, "鸡肉": {"chicken"}, "雞肉": {"chicken"},
    "meat": {"pork", "beef", "chicken", "other_meat"}, "red meat": {"pork", "beef", "other_meat"},
    "肉": {"pork", "beef", "chicken", "other_meat"}, "duck": {"other_meat"}, "lamb": {"other_meat"}, "鸭": {"other_meat"},
    "鴨": {"other_meat"}, "羊肉": {"other_meat"},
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
    "pescatarian": ({"pork", "beef", "chicken", "other_meat"}, set()),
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
        "confidence": est.get("confidence", "high"),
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


def _nutrition_status(key: str, r: dict, target: float, strictness: str) -> dict:
    """Status of one nutrition goal from its low/typical/high totals."""
    t = round(target)
    if key == "max_kcal":
        typical_ok, cautious_ok, cautious = r["typical"] <= target, r["high"] <= target, r["high"]
    else:
        typical_ok, cautious_ok, cautious = r["typical"] >= target, r["low"] >= target, r["low"]
    estimate_status = "meets" if typical_ok and cautious_ok else "likely" if typical_ok else "fails"
    status = "fails" if estimate_status == "likely" and strictness == "strict" else estimate_status
    if key == "max_kcal":
        cautious_text = None if cautious_ok else f"could reach {cautious} kcal, cap {t} kcal"
        text = {"meets": f"At most {cautious} kcal even at the high end (cap {t})",
                "likely": f"Could reach {cautious} kcal (cap {t} kcal)",
                "fails": (f"Could reach {cautious} kcal, over the {t} kcal cap" if typical_ok else
                          f"About {r['typical']} kcal, over the {t} kcal cap")}[status]
        gap = max(0, cautious - target)
    else:
        cautious_text = None if cautious_ok else f"could dip to {cautious} g, goal {t} g"
        text = {"meets": f"At least {cautious} g even at the low end (goal {t} g)",
                "likely": f"Could dip to {cautious} g (goal {t} g)",
                "fails": (f"Could dip to {cautious} g, below the {t} g goal" if typical_ok else
                          f"About {r['typical']} g, short of the {t} g goal")}[status]
        gap = max(0, target - cautious)
    return {"status": status, "estimate_status": estimate_status, "strictness": strictness, "goal": target,
            "low": r["low"], "typical": r["typical"], "high": r["high"],
            "cautious_gap": round(gap, 2), "cautious_text": cautious_text, "text": text}


def goal_status(totals: dict, goals: Goals, strictness: dict | None = None) -> dict:
    """Per nutrition goal: status (after strictness), estimate_status (before), the range, the gap at
    the cautious end and a short text. Only goals that are set appear."""
    strictness = strictness or GOAL_STRICTNESS
    out = {}
    if goals.max_kcal is not None:
        out["max_kcal"] = _nutrition_status("max_kcal", totals["kcal"], goals.max_kcal, strictness["max_kcal"])
    if goals.min_protein_g is not None:
        out["min_protein_g"] = _nutrition_status("min_protein_g", totals["protein_g"], goals.min_protein_g,
                                                 strictness["min_protein_g"])
    return out


GOAL_WORD = {"max_kcal": "calories", "min_protein_g": "protein"}


def order_label(status: str, nutrition: dict, rough: list[str] | None = None) -> str:
    """'Meets your goals' / 'Likely meets (protein could dip to 33 g)' / "Doesn't meet".
    `rough` names ordered dishes with a low-confidence estimate (see LOW_CONFIDENCE)."""
    if status != "likely":
        return ORDER_LABEL[status]
    notes = [f"{GOAL_WORD[k]} {s['cautious_text'].split(',')[0]}" for k, s in nutrition.items()
             if s["status"] == "likely" and s["cautious_text"]]
    if rough:
        notes.append(f"rough estimate for {', '.join(rough)}")
    return ORDER_LABEL["likely"] + (f" ({'; '.join(notes)})" if notes else "")


def evaluate(items: list[dict], goals: Goals, strictness: dict | None = None) -> dict:
    """Totals, goal statuses, checks, trade-offs and unmet goals for one order."""
    kcal, protein = _sum(items, "kcal"), _sum(items, "protein_g")
    totals = {"kcal": kcal, "protein_g": protein}
    missing = [i["name_en"] or i["name_original"] for i in items if i["price"] is None]
    cost = None if missing else round(sum(i["price"] for i in items), 2)
    nutrition = goal_status(totals, goals, strictness)
    checks, unmet, trade_offs = {}, [], []
    as_check = {"meets": "pass", "likely": "likely", "fails": "fail"}

    for key, check in (("max_kcal", "kcal_cap"), ("min_protein_g", "protein_goal")):
        s = nutrition.get(key)
        if s is None:
            checks[check] = "n/a"
            continue
        checks[check] = as_check[s["status"]]
        if s["status"] != "fails":
            continue
        unmet.append(key)
        g = round(s["goal"])
        if key == "max_kcal":
            v, end = (kcal["high"], "High") if s["estimate_status"] == "likely" else (kcal["typical"], "Typical")
            trade_offs.append(f"{end} kcal estimate {v} is {round(v - goals.max_kcal)} over the {g} kcal cap.")
        else:
            v, end = (protein["low"], "Low") if s["estimate_status"] == "likely" else (protein["typical"], "Typical")
            trade_offs.append(f"{end} protein estimate {v} g is {round(goals.min_protein_g - v)} g short of the {g} g goal.")

    budget_status = None
    if goals.budget is None:
        checks["budget"] = "n/a"
    elif cost is None:
        checks["budget"] = "unconfirmed"
        budget_status = {"status": "unconfirmed", "text": f"Can't confirm: no price for {', '.join(missing)}"}
        trade_offs.append(f"Budget unconfirmed: no price on the menu for {', '.join(missing)}.")
    elif cost <= goals.budget:
        checks["budget"] = "pass"
        budget_status = {"status": "meets", "text": f"Within the {_fmt_money(goals.budget)} budget"}
    else:
        checks["budget"] = "fail"
        unmet.append("budget")
        budget_status = {"status": "fails", "text": f"{_fmt_money(cost - goals.budget)} over the {_fmt_money(goals.budget)} budget"}
        trade_offs.append(f"Cost {_fmt_money(cost)} is {_fmt_money(cost - goals.budget)} over the {_fmt_money(goals.budget)} budget.")

    for i in items:
        if i["portion"] == 0.5 and i["price"] is not None:
            trade_offs.append(f"Half portion of {i['name_en'] or i['name_original']} is still charged the full {_fmt_money(i['price'])}.")

    # Order status: the worst goal. An unconfirmed budget is said, but is not a failure (unchanged rule).
    statuses = [s["status"] for s in nutrition.values()] + (["fails"] if checks["budget"] == "fail" else [])
    status = min(statuses, key=STATUS_RANK.get) if statuses else "meets"
    # A rough LLM guess can't back "Meets your goals": cap at likely. Goal statuses stay as computed,
    # so a strict calorie cap is not turned into "fails" by the cap.
    rough = [i["name_en"] or i["name_original"] for i in items if i.get("confidence") == LOW_CONFIDENCE]
    capped = bool(rough) and status == "meets" and bool(statuses)
    if capped:
        status = "likely"
    goal_detail = dict(nutrition)
    if budget_status:
        goal_detail["budget"] = budget_status
    return {
        "totals": totals,
        "cost": cost,
        "cost_known": cost is not None,
        "missing_prices": missing,
        "checks": checks,
        "goal_status": goal_detail,
        "order_status": status,
        "order_label": order_label(status, nutrition, rough),
        "low_confidence_dishes": rough,
        "capped_by_confidence": capped,
        "has_goals": bool(statuses) or checks["budget"] == "unconfirmed",
        "feasible": not unmet,  # every goal reaches an acceptable status under GOAL_STRICTNESS
        "unmet": unmet,
        "trade_offs": trade_offs,
    }


def _required(key: str, r: dict, strictness: dict | None = None) -> float:
    """The value a goal is judged on under its strictness: the cautious end, or the typical value."""
    strict = (strictness or GOAL_STRICTNESS)[key] == "strict"
    if key == "max_kcal":
        return r["high"] if strict else r["typical"]
    return r["low"] if strict else r["typical"]


def _closest_margin(ev: dict, goals: Goals) -> float:
    """For orders that fail: the typical margin, with the budget as one more goal when the cost is known."""
    m = [typical_margin(ev["totals"], goals)] if (goals.max_kcal or goals.min_protein_g) else []
    if goals.budget and ev["cost"] is not None:
        m.append((goals.budget - ev["cost"]) / goals.budget)
    return min(m) if m else 0.0


def typical_margin(totals: dict, goals: Goals) -> float:
    """The smaller of kcal headroom under the cap and protein over the goal, on the typical values,
    each relative to its goal. 0.2 = the tightest goal has 20% to spare."""
    m = []
    if goals.max_kcal:
        m.append((goals.max_kcal - totals["kcal"]["typical"]) / goals.max_kcal)
    if goals.min_protein_g:
        m.append((totals["protein_g"]["typical"] - goals.min_protein_g) / goals.min_protein_g)
    return min(m) if m else 0.0


def _no_estimate_reason(rec: dict) -> str:
    """Why a dish has no estimate: the knowledge-base reason, then each fallback step that failed
    (menusnap/fallback.py records them in fallback_trail)."""
    kb = rec.get("reason") or "not in knowledge base"
    trail = rec.get("fallback_trail") or []
    if not trail:
        return f"No nutrition estimate ({kb})."
    return f"No nutrition estimate. Knowledge base: {kb}; " + "; ".join(t.rstrip(".") for t in trail) + "."


def _prefer_cheaper(goals: Goals):
    """Comparator for feasible options (key, option), best first. Orders with the same status,
    budget confirmation and preference fit and two known, different costs: the cheaper one wins
    unless the pricier one is clearly better on a goal and no worse on the other: its typical protein
    is more than 10% of the protein goal higher, or its typical kcal more than 10% of the cap lower.
    (Without "no worse", 122 fewer kcal would let a pricier order with 6 g less protein win.)
    Anything else keeps the usual key order (status, budget, margin, fit, cost)."""
    def cmp(a, b):
        (ka, oa), (kb, ob) = a, b
        same = ka[0] == kb[0] and ka[1] == kb[1] and oa["preference_fit"] == ob["preference_fit"]
        if same and oa["cost"] is not None and ob["cost"] is not None and oa["cost"] != ob["cost"]:
            cheap, dear = (oa, ob) if oa["cost"] < ob["cost"] else (ob, oa)
            more_protein = dear["totals"]["protein_g"]["typical"] - cheap["totals"]["protein_g"]["typical"]
            fewer_kcal = cheap["totals"]["kcal"]["typical"] - dear["totals"]["kcal"]["typical"]
            p_goal, k_cap = goals.min_protein_g, goals.max_kcal
            better_p = bool(p_goal) and more_protein > CLEARLY_BETTER * p_goal
            better_k = bool(k_cap) and fewer_kcal > CLEARLY_BETTER * k_cap
            worse_p = bool(p_goal) and more_protein < 0
            worse_k = bool(k_cap) and fewer_kcal < 0
            better = (better_p and not worse_k) or (better_k and not worse_p)
            winner = dear if better else cheap
            return -1 if winner is oa else 1
        return -1 if ka > kb else (1 if ka < kb else 0)
    return cmp_to_key(cmp)


def optimize(dishes: list[Dish], records: dict[str, dict], goals: Goals, top_k: int = TOP_K) -> dict:
    prefs = parse_preferences(goals.preferences)
    style = goals.meal_style
    max_items = MAX_ITEMS.get(style, 3)

    candidates, excluded = [], []
    for dish in dishes:
        rec = records.get(dish.id, {})
        est = rec.get("estimate")
        if est is None:
            excluded.append({"dish_id": dish.id, "name": dish.name_en or dish.name_original, "reason": _no_estimate_reason(rec)})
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
    max_protein_req, min_kcal_req = 0, None  # at the end each goal is judged on (GOAL_STRICTNESS)

    for k in range(1, min(max_items, len(candidates)) + 1):
        for combo in combinations(candidates, k):
            for portions in product((0.5, 1.0), repeat=k):
                items = [item_cache[(d.id, p)] for (d, e), p in zip(combo, portions)]
                ev = evaluate(items, goals)
                kcal, protein = ev["totals"]["kcal"], ev["totals"]["protein_g"]
                max_protein_low = max(max_protein_low, protein["low"])
                min_kcal_high = kcal["high"] if min_kcal_high is None else min(min_kcal_high, kcal["high"])
                p_req, k_req = _required("min_protein_g", protein), _required("max_kcal", kcal)
                max_protein_req = max(max_protein_req, p_req)
                min_kcal_req = k_req if min_kcal_req is None else min(min_kcal_req, k_req)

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
                status = STATUS_RANK[ev["order_status"]]
                if has_protein:
                    # Status, then the margin on the typical values (the tightest goal), then cost.
                    key = (status, budget_confirmed, round(typical_margin(ev["totals"], goals), 3), fit, cost_key)
                elif has_kcal:
                    # Same preference fit: the order with the most food under the cap. "light"
                    # style already prefers light dishes through `fit`.
                    key = (status, budget_confirmed, fit, kcal["typical"], cost_key)
                else:
                    density = protein["typical"] / max(kcal["typical"], 1)
                    key = (status, budget_confirmed, fit, round(density, 3), cost_key)

                option = {"items": items, **ev, "preference_fit": round(fit, 2), "matched_preferences": matched}
                dish_set = frozenset(i["dish_id"] for i in items)
                if ev["feasible"]:
                    if dish_set not in best_by_set or key > best_by_set[dish_set][0]:
                        best_by_set[dish_set] = (key, option)
                else:
                    # No acceptable status: closest first by the fewest failed strict goals (a strict
                    # goal is a limit), then the fewest failed goals, then the margin on the typical
                    # values (a known cost over the budget counts as a goal), then the usual key.
                    strict_failed = sum(1 for g in ev["unmet"] if GOAL_STRICTNESS.get(g) == "strict")
                    ckey = (-strict_failed, -len(ev["unmet"]), round(_closest_margin(ev, goals), 3)) + key
                    if dish_set not in closest_by_set or ckey > closest_by_set[dish_set][0]:
                        closest_by_set[dish_set] = (ckey, option)

    if best_by_set:
        ranked = sorted(best_by_set.values(), key=lambda x: x[0], reverse=True)
        if has_protein:  # the margin-ranked case; kcal-only ranking (most food under the cap) is unchanged
            ranked = sorted(ranked, key=_prefer_cheaper(goals))
        ranked = ranked[:top_k]
        result["status"] = "feasible"
    else:
        ranked = sorted(closest_by_set.values(), key=lambda x: x[0], reverse=True)[:top_k]
        result["status"] = "infeasible"
    result["options"] = [dict(opt, rank=i + 1) for i, (_, opt) in enumerate(ranked)]

    diag = {"max_reachable_protein_low_g": max_protein_low, "min_reachable_kcal_high": min_kcal_high,
            "max_reachable_protein_judged_g": max_protein_req, "min_reachable_kcal_judged": min_kcal_req,
            "strictness": dict(GOAL_STRICTNESS), "candidates": len(candidates), "notes": notes}
    priced = [d.price for d, _ in candidates if d.price is not None]
    diag["cheapest_known_price"] = min(priced) if priced else None
    if result["status"] == "infeasible":
        unmet = set(result["options"][0]["unmet"]) if result["options"] else set()
        reasons = []
        p_end = "low" if GOAL_STRICTNESS["min_protein_g"] == "strict" else "typical"
        k_end = "high" if GOAL_STRICTNESS["max_kcal"] == "strict" else "typical"
        if "min_protein_g" in unmet and goals.min_protein_g and max_protein_req < goals.min_protein_g:
            reasons.append(f"No order of up to {max_items} dishes reaches {round(goals.min_protein_g)} g protein ({p_end} estimate); the most is {max_protein_req} g.")
        if "max_kcal" in unmet and goals.max_kcal and min_kcal_req is not None and min_kcal_req > goals.max_kcal:
            reasons.append(f"Even the lightest single half portion has a {k_end} estimate of {min_kcal_req} kcal, over the {round(goals.max_kcal)} kcal cap.")
        if "budget" in unmet and goals.budget and diag["cheapest_known_price"] and diag["cheapest_known_price"] > goals.budget:
            reasons.append(f"The cheapest priced dish costs {_fmt_money(diag['cheapest_known_price'])}, over the {_fmt_money(goals.budget)} budget.")
        if not reasons:
            reasons.append("Each goal can be met on its own, but not all of them in the same order.")
        diag["why_infeasible"] = reasons
    result["diagnostics"] = diag
    return result


# --- closing the gap -----------------------------------------------------------------------------


def _goal_phrase(key: str, goals: Goals) -> str:
    return {"max_kcal": f"stay under the {round(goals.max_kcal or 0)} kcal cap",
            "min_protein_g": f"reach {round(goals.min_protein_g or 0)} g protein",
            "budget": f"stay within the ${goals.budget or 0:,.2f} budget"}[key]


def gap_suggestion(items: list[dict], dishes: list[Dish], records: dict[str, dict], goals: Goals) -> dict | None:
    """Only when the order's status is "fails": look for ONE change that gives every goal an
    acceptable status (same rule as the optimizer): eat the whole order of a dish ordered as a half
    (no extra cost: the full price is already charged), or add one more menu dish at half or full.
    Only dishes on this menu with an estimate, and not excluded by preferences, are tried. The
    working change that adds the fewest high-estimate kcal is returned (then the cheapest).
    Returns None when the order does not fail."""
    ev0 = evaluate(items, goals)
    if ev0["order_status"] != "fails" or not ev0["unmet"]:
        return None
    open_goals = list(ev0["unmet"])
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
        if not ev["feasible"]:  # same rule as the optimizer
            continue
        # Fewest extra calories first (high estimate), then cheapest: a protein-dense side beats a
        # cheap filler that only just tips the estimate over the line.
        key = (ev["totals"]["kcal"]["high"], added_cost if added_cost is not None else float("inf"))
        if best is None or key < best[0]:
            best = (key, action, dish_id, portion, added_cost, new_items, ev)
    if best is None:
        return {"found": False, "goals": open_goals,
                "text": f"No single change on this menu (adding one dish, or eating the whole order of a half) "
                        f"would {phrase} while keeping your other goals, under the current estimates."}

    _, action, dish_id, portion, added_cost, new_items, ev = best
    d, t = menu[dish_id], ev["totals"]
    name = d.name_en or d.name_original
    if action == "upsize":
        lead = f"Eat the whole order of {name} instead of half (no extra cost: the full price is already charged)"
    else:
        cost = "price not on the menu" if added_cost is None else f"+${added_cost:,.2f}"
        lead = f"Add {'a full order' if portion == 1.0 else 'half an order'} of {name} ({cost})"
    outcome = "meet your goals" if ev["order_status"] == "meets" else "likely meet your goals"
    text = (f"{lead} to {phrase}: the order would then {outcome} under the current estimates, about "
            f"{t['kcal']['low']}–{t['kcal']['high']} kcal and {t['protein_g']['low']}–{t['protein_g']['high']} g protein in total"
            + (f", ${ev['cost']:,.2f} altogether" if ev["cost"] is not None else "") + ".")
    if len(new_items) > max_items:
        text += f" That is {len(new_items)} dishes, more than the {max_items} normally combined for this meal style."
    return {"found": True, "goals": open_goals, "action": action, "dish_id": dish_id,
            "portion": "full" if portion == 1.0 else "half", "added_cost": added_cost,
            "new_order": [{"dish_id": i["dish_id"], "portion": i["portion_label"]} for i in new_items],
            "new_totals": t, "new_cost": ev["cost"], "new_status": ev["order_status"], "text": text}
