"""Audit how every knowledge-base dish gets its serving weight, and compare with USDA restaurant orders.

Read-only: uses the current knowledge base, Project 1's portion rules and the committed USDA
restaurant snapshot (data/restaurant_portion_references.json). No network. Writes
eval/results/portion_audit.md and portion_audit.json.

How serving weight reaches the numbers (current code):
1. menusnap/kb.py serving_grams(): either Project 1's estimate_portion_size(food, quantity, unit)
   -> grams_low / grams_high, or an explicit {grams_low, grams_high} in data/kb_dishes.json.
2. p1 template_lines(recipe, grams_low, grams_high) scales every ingredient by grams / reference
   serving: low uses grams_low, high uses grams_high, typical uses their MIDPOINT (Project 1's
   grams_typical is not used by template_lines).
3. kcal and protein = sum(ingredient grams x USDA per 100 g). So kcal and protein are linear in the
   serving weight: doubling grams_low and grams_high doubles every number.
4. menusnap/optimize.py multiplies by the portion (0.5 or 1), checks the HIGH kcal against the cap
   and the LOW protein against the goal; menusnap/verify.py recomputes the same way.

Run:  uv run python scripts/audit_portions.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from menusnap import p1  # noqa: E402
from menusnap.kb import KB, full_serving_nutrition  # noqa: E402

RESULTS = ROOT / "eval" / "results"


def serving_source(entry: dict) -> dict:
    s = entry["serving"]
    if "grams_low" in s:
        return {"low": s["grams_low"], "p1_typical": None, "high": s["grams_high"],
                "source": "MenuSnap explicit range (my assumption)", "rule": s.get("note", "")}
    food = s.get("portion_as") or entry.get("p1_recipe") or entry["name_en"]
    r = json.loads(p1.estimate_portion_size(food, s["quantity"], s["unit"]))
    category = p1.tools.find_portion_category(" ".join(food.lower().split())) or p1.tools.PORTION_RULES["generic_category_by_unit"][s["unit"]]
    rule = p1.tools.PORTION_RULES["categories"][category]["units"][s["unit"]]
    return {"low": r["grams_low"], "p1_typical": r["grams_typical"], "high": r["grams_high"],
            "source": f"Project 1 portion rule '{category}' x {s['quantity']:g} {s['unit']} ({rule['source']})",
            "rule": r["assumption"]}


def density(n: dict, key: str) -> dict:
    g = n["grams"]
    mid = (g["low"] + g["high"]) / 2
    return {"low": n[key]["low"] / g["low"] * 100, "typical": n[key]["typical"] / mid * 100, "high": n[key]["high"] / g["high"] * 100}


def main() -> None:
    refs = json.loads((ROOT / "data" / "restaurant_portion_references.json").read_text(encoding="utf-8"))["references"]
    by_dish: dict[str, list] = {}
    for r in refs:
        if r["menusnap_dish_id"]:
            by_dish.setdefault(r["menusnap_dish_id"], []).append(r)

    audit = []
    for kb_id, entry in KB.items():
        src = serving_source(entry)
        n = full_serving_nutrition(kb_id)
        ev = by_dish.get(kb_id, [])
        audit.append({
            "dish": entry["name_en"], "id": kb_id, "course": entry["course"],
            "low_g": src["low"], "modeled_typical_g": (src["low"] + src["high"]) / 2, "p1_typical_g": src["p1_typical"],
            "high_g": src["high"], "source": src["source"],
            "evidence": "; ".join(f"{r['match_quality']}: USDA {r['fdc_id']} " +
                                  (f"order {r['order_portion']['gram_weight']:g} g" if r["order_portion"] else "no order weight")
                                  for r in ev) or "none",
            "kcal": {k: round(v) for k, v in n["kcal"].items()},
            "protein_g": {k: round(v) for k, v in n["protein_g"].items()},
        })

    compare = []
    for r in refs:
        if r["match_quality"] not in ("direct", "partial"):
            continue
        n = full_serving_nutrition(r["menusnap_dish_id"])
        kd, pd = density(n, "kcal"), density(n, "protein_g")
        ref_k, ref_p = r["kcal_per_100g"]["per_100g"], r["protein_per_100g"]["per_100g"]
        row = {
            "dish_id": r["menusnap_dish_id"], "match": r["match_quality"], "usda": r["usda_description"], "fdc_id": r["fdc_id"],
            "current_low_g": n["grams"]["low"], "current_high_g": n["grams"]["high"],
            "current_mid_g": (n["grams"]["low"] + n["grams"]["high"]) / 2,
            "ref_order_g": r["order_portion"]["gram_weight"] if r["order_portion"] else None,
            "ref_order_samples": r["order_portion"]["data_points"] if r["order_portion"] else None,
            "ours_kcal_100g": {k: round(v) for k, v in kd.items()}, "ref_kcal_100g": ref_k,
            "kcal_density_diff_pct": round(100 * (kd["typical"] - ref_k) / ref_k),
            "ours_protein_100g": {k: round(v, 1) for k, v in pd.items()}, "ref_protein_100g": ref_p,
            "protein_density_diff_pct": round(100 * (pd["typical"] - ref_p) / ref_p),
            "same_density_as_fndds": (r.get("fndds_overlap") or {}).get("same_kcal_density"),
            "current_kcal": {k: round(v) for k, v in n["kcal"].items()},
        }
        if r["per_order"]:
            w = r["per_order"]["grams"]
            row["ref_order_kcal"] = r["per_order"]["kcal"]
            row["ref_order_protein_g"] = r["per_order"]["protein_g"]
            row["ours_kcal_at_ref_weight"] = {k: round(v * w / 100) for k, v in kd.items()}
            row["ref_order_kcal_in_current_range"] = n["kcal"]["low"] <= r["per_order"]["kcal"] <= n["kcal"]["high"]
            row["serving_weight_ratio_ref_over_mid"] = round(w / row["current_mid_g"], 2)
        compare.append(row)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "portion_audit.json").write_text(json.dumps({"audit": audit, "reference_comparison": compare}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    L = ["# Portion audit (current assumptions)", "",
         "Read-only audit of how each knowledge-base dish gets its serving weight. Built by `scripts/audit_portions.py` "
         "from the current code and data. `modeled typical` is the midpoint MenuSnap actually uses (Project 1's "
         "`template_lines` scales the typical estimate by the midpoint of low and high, not by the portion rule's "
         "`grams_typical`, shown separately).", "",
         "| # | dish | course | low g | modeled typical g | P1 rule typical g | high g | source of serving weight | USDA restaurant evidence | kcal low/typ/high |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for i, a in enumerate(audit, 1):
        L.append(f"| {i} | {a['dish']} | {a['course']} | {a['low_g']:g} | {a['modeled_typical_g']:g} | "
                 f"{'' if a['p1_typical_g'] is None else f'{a['p1_typical_g']:g}'} | {a['high_g']:g} | {a['source']} | {a['evidence']} | "
                 f"{a['kcal']['low']}/{a['kcal']['typical']}/{a['kcal']['high']} |")
    n_p1 = sum(a["source"].startswith("Project 1") for a in audit)
    n_ev = sum(a["evidence"] != "none" for a in audit)
    L += ["", f"{n_p1} dishes use a Project 1 portion rule, {len(audit) - n_p1} use an explicit MenuSnap range. "
              f"Every serving weight is an assumption; {n_ev} of {len(audit)} dishes have any USDA restaurant record "
              "(direct or partial), and none of these weights was set from that evidence.", "",
          "## Current estimates vs USDA SR Legacy restaurant records (direct and partial matches)", "",
          "Calibration reference, not independent validation. kcal/protein per 100 g for several records equal the FNDDS "
          "values already used in `offline_results.md` (column *same as FNDDS*), so the density comparison is not new evidence; "
          "the order weights are.", "",
          "| dish | match | USDA record | current g (low–high) | USDA order g (samples) | order / current midpoint | "
          "kcal/100 g ours vs USDA | protein/100 g ours vs USDA | same as FNDDS | current kcal range | USDA kcal per order | ours at USDA weight (low–high) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in compare:
        order = f"{c['ref_order_g']:g} ({c['ref_order_samples']})" if c["ref_order_g"] else "none"
        L.append(f"| {c['dish_id']} | {c['match']} | {c['usda']} ({c['fdc_id']}) | {c['current_low_g']}–{c['current_high_g']} | {order} | "
                 f"{c.get('serving_weight_ratio_ref_over_mid', '–')} | {c['ours_kcal_100g']['typical']} vs {c['ref_kcal_100g']:g} ({c['kcal_density_diff_pct']:+d}%) | "
                 f"{c['ours_protein_100g']['typical']} vs {c['ref_protein_100g']:g} ({c['protein_density_diff_pct']:+d}%) | "
                 f"{'yes' if c['same_density_as_fndds'] else ('no' if c['same_density_as_fndds'] is False else 'n/a')} | "
                 f"{c['current_kcal']['low']}–{c['current_kcal']['high']} | {c.get('ref_order_kcal', '–')} | "
                 f"{(str(c['ours_kcal_at_ref_weight']['low']) + '–' + str(c['ours_kcal_at_ref_weight']['high'])) if 'ours_kcal_at_ref_weight' in c else '–'} |")
    (RESULTS / "portion_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    try:  # Windows consoles default to cp1252, which cannot print Chinese dish names
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):  # not a reconfigurable text stream: keep it as is
        pass
    main()
