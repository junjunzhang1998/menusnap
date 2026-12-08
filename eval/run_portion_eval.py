"""Portion-profile sensitivity eval. Deterministic: no network, no real LLM.

1. Scenario sensitivity: every scenario in eval/scenarios.json run in mode C (fake LLM) under the
   Small, Regular and Large profiles. Regular is the setting all historical results used.
2. USDA restaurant calibration comparison: MenuSnap's estimates under each profile vs the USDA SR
   Legacy restaurant records that have an order weight (data/restaurant_portion_references.json).
   These order weights also anchor the Large profile, so this is a CALIBRATION comparison, not
   independent validation; and several kcal densities are the same numbers as the FNDDS check in
   offline_results.md.

Writes eval/results/portion_sensitivity.md and portion_sensitivity.json.
Run:  uv run python -m eval.run_portion_eval
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.checks import scenario_dishes, scenario_fallback, scenario_goals  # noqa: E402
from eval.fakes import cached_embedder, make_fake_llm  # noqa: E402
from menusnap.kb import KB, USDA_RESTAURANT_REFS, full_serving_nutrition  # noqa: E402
from menusnap.pipeline import run  # noqa: E402

PROFILES = ("small", "regular", "large")
RESULTS = ROOT / "eval" / "results"


def scenario_sensitivity() -> dict:
    embedder = cached_embedder()
    scenarios = json.loads((ROOT / "eval" / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    rows = []
    for s in scenarios:
        row = {"scenario": s["id"], "expected_regular": s["expect"]["status"]}
        for p in PROFILES:
            goals = scenario_goals(s).model_copy(update={"portion_profile": p})
            r = run(make_fake_llm(embedder), embedder, goals, mode="C", dishes=scenario_dishes(s), fallback=scenario_fallback(s))
            rec = r.get("recommendation") or {}
            row[p] = {
                "status": (r.get("optimizer") or {}).get("status"),
                "order": [f"{i['portion_label']} {i['name_en']}" for i in rec.get("items", [])],
                "kcal_high": (rec.get("totals") or {}).get("kcal", {}).get("high"),
                "protein_low": (rec.get("totals") or {}).get("protein_g", {}).get("low"),
                "half_portions": sum(i["portion"] == 0.5 for i in rec.get("items", [])),
                "unmet": rec.get("unmet", []),
                "verify_passed": (r.get("critic") or {}).get("passed"),
                "claims_honest": not any(c["name"] == "claims_match_checks" and not c["passed"] for c in (r.get("critic") or {}).get("checks", [])),
            }
        row["status_changes"] = len({row[p]["status"] for p in PROFILES}) > 1
        rows.append(row)
    summary = {p: {"feasible": sum(r[p]["status"] == "feasible" for r in rows),
                   "verify_passed": sum(bool(r[p]["verify_passed"]) for r in rows),
                   "claims_honest": sum(r[p]["claims_honest"] for r in rows),
                   "runs_with_half_portions": sum(r[p]["half_portions"] > 0 for r in rows)} for p in PROFILES}
    regular_matches_expected = sum(r["regular"]["status"] == r["expected_regular"] for r in rows)
    return {"rows": rows, "summary": summary, "n": len(rows), "status_changes": sum(r["status_changes"] for r in rows),
            "regular_matches_expected": regular_matches_expected}


def usda_calibration() -> list[dict]:
    rows = []
    for dish_id, refs in USDA_RESTAURANT_REFS.items():
        for ref in refs:
            if not ref["order_grams"]:
                continue  # cup or piece weights are not full orders
            row = {"dish": KB[dish_id]["name_en"], "dish_id": dish_id, "match": ref["match_quality"], "usda": ref["description"],
                   "fdc_id": ref["fdc_id"], "usda_order_g": ref["order_grams"], "usda_order_kcal": ref["per_order"]["kcal"],
                   "usda_order_protein": ref["per_order"]["protein_g"], "usda_kcal_100g": ref["kcal_per_100g"],
                   "usda_protein_100g": ref["protein_per_100g"], "profiles": {}}
            for p in PROFILES:
                n = full_serving_nutrition(dish_id, p)
                g = n["grams"]
                mid = (g["low"] + g["high"]) / 2
                kcal_density = 100 * n["kcal"]["typical"] / mid
                protein_density = 100 * n["protein_g"]["typical"] / mid
                row["profiles"][p] = {
                    "grams": g,
                    "weight_error_pct": round(100 * (mid - ref["order_grams"]) / ref["order_grams"]),
                    "kcal_range": [round(n["kcal"][k]) for k in ("low", "typical", "high")],
                    "protein_range": [round(n["protein_g"][k]) for k in ("low", "typical", "high")],
                    "order_kcal_error_pct": round(100 * (n["kcal"]["typical"] - ref["per_order"]["kcal"]) / ref["per_order"]["kcal"]),
                    "usda_kcal_in_range": n["kcal"]["low"] <= ref["per_order"]["kcal"] <= n["kcal"]["high"],
                    "usda_protein_in_range": n["protein_g"]["low"] <= ref["per_order"]["protein_g"] <= n["protein_g"]["high"],
                    "protein_low_above_usda": n["protein_g"]["low"] > ref["per_order"]["protein_g"],
                    "kcal_high_below_usda": n["kcal"]["high"] < ref["per_order"]["kcal"],
                }
                row["kcal_density_error_pct"] = round(100 * (kcal_density - ref["kcal_per_100g"]) / ref["kcal_per_100g"])
                row["protein_density_error_pct"] = round(100 * (protein_density - ref["protein_per_100g"]) / ref["protein_per_100g"])
            rows.append(row)
    return rows


def to_markdown(sens: dict, cal: list[dict]) -> str:
    L = ["# Portion-profile sensitivity (deterministic)", "",
         "Built by `eval/run_portion_eval.py`: no network and no real LLM (the matcher, generator and critic are the "
         "stand-ins in `eval/fakes.py`). Regular is the original serving assumption that every historical result "
         "(`offline_results.md`, `live_results.md`) used.", "",
         f"## 1. Scenarios under each profile ({sens['n']} scenarios, mode C)", "",
         "| profile | feasible | verify_order passed | claims match the checks | runs using a half order |", "|---|---|---|---|---|"]
    for p in PROFILES:
        s = sens["summary"][p]
        L.append(f"| {p} | {s['feasible']}/{sens['n']} | {s['verify_passed']}/{sens['n']} | {s['claims_honest']}/{sens['n']} | {s['runs_with_half_portions']}/{sens['n']} |")
    L += ["", f"Regular reproduces the expected status in {sens['regular_matches_expected']}/{sens['n']} scenarios. "
              f"{sens['status_changes']} scenarios change feasibility between profiles.", "",
          "| scenario | small | regular | large |", "|---|---|---|---|"]
    for r in sens["rows"]:
        cell = lambda x: f"{x['status']}: {', '.join(x['order'])} (kcal high {x['kcal_high']}, protein low {x['protein_low']})"  # noqa: E731
        L.append(f"| {r['scenario']} | {cell(r['small'])} | {cell(r['regular'])} | {cell(r['large'])} |")
    L += ["", "## 2. USDA restaurant orders vs MenuSnap (calibration, not validation)", "",
          "The USDA order weights below also set the Large profile's midpoint for plated entrées and noodle plates, so "
          "agreement on weight is expected by construction. kcal/protein per 100 g do not depend on the profile (the "
          "recipe never changes); for kung pao and General Tso's they are the same numbers as the FNDDS check in "
          "`offline_results.md`. Only directly or partially matched records with a full-order weight are listed.", "",
          "| dish | match | USDA order g | kcal/100 g error | protein/100 g error | profile | MenuSnap order g | weight error | MenuSnap kcal (low/typ/high) | USDA kcal | typical kcal error | USDA kcal in range | MenuSnap protein (low/typ/high) | USDA protein | USDA protein in range | protein low above USDA |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in cal:
        for p in PROFILES:
            x = r["profiles"][p]
            L.append(f"| {r['dish']} | {r['match']} | {r['usda_order_g']:g} | {r['kcal_density_error_pct']:+d}% | {r['protein_density_error_pct']:+d}% | "
                     f"{p} | {x['grams']['low']}–{x['grams']['high']} | {x['weight_error_pct']:+d}% | {'/'.join(map(str, x['kcal_range']))} | "
                     f"{r['usda_order_kcal']} | {x['order_kcal_error_pct']:+d}% | {'yes' if x['usda_kcal_in_range'] else 'NO'} | "
                     f"{'/'.join(map(str, x['protein_range']))} | {r['usda_order_protein']:g} | {'yes' if x['usda_protein_in_range'] else 'NO'} | "
                     f"{'YES' if x['protein_low_above_usda'] else 'no'} |")
    L += ["", "How to read this:",
          "- Larger orders fix the under-estimate for dishes whose recipe density is close to USDA's (General Tso's, sweet and "
          "sour pork) but make dishes whose recipe is much denser than USDA's (kung pao, chicken chow mein) over-estimate more.",
          "- Over-estimating kcal makes the calorie-cap check stricter, but it is not universally safe: when MenuSnap's protein "
          "density is higher than USDA's, its low protein estimate can be above the real amount, and the protein-goal check "
          "becomes optimistic (column *protein low above USDA*).",
          "- These are averages of US Chinese restaurant orders from USDA SR Legacy; a given restaurant can differ a lot.",
          "- Recipe composition was not recalibrated; the density errors above remain a limitation."]
    return "\n".join(L) + "\n"


def main() -> None:
    sens, cal = scenario_sensitivity(), usda_calibration()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "portion_sensitivity.json").write_text(json.dumps({"scenarios": sens, "usda_calibration": cal}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (RESULTS / "portion_sensitivity.md").write_text(to_markdown(sens, cal), encoding="utf-8")
    for p in PROFILES:
        print(p, sens["summary"][p])
    print(f"regular matches expected: {sens['regular_matches_expected']}/{sens['n']}; status changes: {sens['status_changes']}")
    print("Wrote eval/results/portion_sensitivity.md")


if __name__ == "__main__":
    try:  # Windows consoles default to cp1252, which cannot print Chinese dish names
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):  # not a reconfigurable text stream: keep it as is
        pass
    main()
