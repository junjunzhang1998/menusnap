"""Offline eval: no network, no real LLM. Same numbers every run.

1. Scenarios (eval/scenarios.json) through modes B and C with the deterministic fake LLM
   (eval/fakes.py), scored by the checks in eval/checks.py. This tests estimate -> optimize ->
   verify, not the LLM's writing (the live eval does that).
2. Retrieval: hit@1/3/5 and MRR for dense-only, keyword-only and hybrid (RRF) over
   eval/retrieval_queries.json, with precomputed query vectors.
3. USDA FNDDS references: MenuSnap's per-100 g estimate vs the FNDDS mixed-dish value.

Writes eval/results/offline_results.md and offline_results.json.
Run:  uv run python -m eval.run_offline
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.checks import run_checks, scenario_dishes, scenario_fallback, scenario_goals  # noqa: E402
from eval.fakes import cached_embedder, make_fake_llm  # noqa: E402
from menusnap.kb import KB, full_serving_nutrition  # noqa: E402
from menusnap.pipeline import run  # noqa: E402
from menusnap.retrieval import query_text, retrieve  # noqa: E402

EVAL_DIR = ROOT / "eval"
RESULTS = EVAL_DIR / "results"


def load(name: str, key: str) -> list[dict]:
    return json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))[key]


def eval_scenarios(modes=("B", "C")) -> dict:
    embedder = cached_embedder()
    rows = []
    for s in load("scenarios.json", "scenarios"):
        for mode in modes:
            result = run(make_fake_llm(embedder), embedder, scenario_goals(s), mode=mode, dishes=scenario_dishes(s),
                         fallback=scenario_fallback(s))
            checks = run_checks(s, result)
            rows.append({"scenario": s["id"], "tags": s["tags"], "mode": mode, "expected": s["expect"]["status"],
                         "optimizer_status": result.get("optimizer", {}).get("status"),
                         "order_status": (result.get("recommendation") or {}).get("order_status"),
                         "passed": all(c["passed"] for c in checks), "checks": checks,
                         "order": [(i["name_en"], i["portion_label"]) for i in (result.get("recommendation") or {}).get("items", [])]})
    by_tag: dict[str, list[bool]] = {}
    for r in rows:
        for t in r["tags"]:
            by_tag.setdefault(t, []).append(r["passed"])
    status_counts = {s: sum(r["order_status"] == s for r in rows if r["mode"] == "C") for s in ("meets", "likely", "fails")}
    return {"rows": rows, "passed": sum(r["passed"] for r in rows), "total": len(rows), "order_status_mode_c": status_counts,
            "by_tag": {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_tag.items())}}


def eval_retrieval() -> dict:
    vectors = cached_embedder()
    queries = [q for q in load("retrieval_queries.json", "queries") if q["expected"]]
    out = {}
    for mode in ("dense", "keyword", "hybrid"):
        hits = {1: 0, 3: 0, 5: 0}
        mrr, misses = 0.0, []
        for q in queries:
            vec = vectors.embed([query_text(q["name_original"], q["name_en"])])[0]
            ids = [c.kb_id for c in retrieve([q["name_original"], q["name_en"]], vec, top_k=5, mode=mode).candidates]
            rank = ids.index(q["expected"]) + 1 if q["expected"] in ids else None
            for k in hits:
                hits[k] += bool(rank and rank <= k)
            mrr += 1 / rank if rank else 0.0
            if rank != 1:
                misses.append({"query": q["name_en"], "expected": q["expected"], "top3": ids[:3]})
        n = len(queries)
        out[mode] = {"hit@1": round(hits[1] / n, 3), "hit@3": round(hits[3] / n, 3), "hit@5": round(hits[5] / n, 3),
                     "mrr": round(mrr / n, 3), "n": n, "misses": misses}
    return out


def eval_fndds() -> dict:
    refs = json.loads((ROOT / "data" / "fndds_references.json").read_text(encoding="utf-8"))["references"]
    rows = []
    for kb_id, ref in refs.items():
        n = full_serving_nutrition(kb_id)
        grams_mid = (n["grams"]["low"] + n["grams"]["high"]) / 2
        ours_kcal = 100 * n["kcal"]["typical"] / grams_mid
        ours_protein = 100 * n["protein_g"]["typical"] / grams_mid
        ref_kcal, ref_protein = ref["per_100g"]["calories_kcal"], ref["per_100g"]["protein_g"]
        low_100 = 100 * n["kcal"]["low"] / n["grams"]["low"]
        high_100 = 100 * n["kcal"]["high"] / n["grams"]["high"]
        rows.append({
            "dish": KB[kb_id]["name_en"], "fndds": ref["description"], "fdc_id": ref["fdc_id"],
            "ours_kcal_100g": round(ours_kcal), "fndds_kcal_100g": ref_kcal,
            "kcal_error_pct": round(100 * (ours_kcal - ref_kcal) / ref_kcal),
            "fndds_in_our_range": low_100 <= ref_kcal <= high_100,
            "ours_protein_100g": round(ours_protein, 1), "fndds_protein_100g": ref_protein,
            "protein_error_pct": round(100 * (ours_protein - ref_protein) / ref_protein) if ref_protein else None,
        })
    kcal_abs = [abs(r["kcal_error_pct"]) for r in rows]
    prot_abs = [abs(r["protein_error_pct"]) for r in rows if r["protein_error_pct"] is not None]
    return {"rows": rows, "median_abs_kcal_error_pct": statistics.median(kcal_abs),
            "median_abs_protein_error_pct": statistics.median(prot_abs),
            "fndds_within_range": f"{sum(r['fndds_in_our_range'] for r in rows)}/{len(rows)}",
            "over_estimates": sum(r["kcal_error_pct"] > 0 for r in rows)}


def to_markdown(scen: dict, ret: dict, fnd: dict) -> str:
    lines = ["# MenuSnap offline eval", "",
             "No network and no real LLM: the matcher, generator and critic are the deterministic stand-ins in "
             "`eval/fakes.py`. This measures the Python parts (matching rules, estimates, optimizer, verify_order). "
             "The LLM's own behavior is measured by `eval/run_live.py`.", "",
             f"## Scenarios: {scen['passed']}/{scen['total']} runs pass every check (modes B and C)", "",
             "Goal status rule: calorie cap strict (high estimate <= cap), protein typical (typical estimate >= goal; "
             "\"likely\" when only the typical estimate reaches it). Mode C order status: "
             + ", ".join(f"{k} {v}" for k, v in scen["order_status_mode_c"].items()) + ".", "",
             "| scenario | mode | expected | optimizer | status | pass | order | failed checks |", "|---|---|---|---|---|---|---|---|"]
    for r in scen["rows"]:
        failed = "; ".join(f"{c['name']} ({c['detail']})" for c in r["checks"] if not c["passed"]) or ""
        order = ", ".join(f"{p} {n}" for n, p in r["order"])
        lines.append(f"| {r['scenario']} | {r['mode']} | {r['expected']} | {r['optimizer_status']} | {r['order_status']} | {'yes' if r['passed'] else 'NO'} | {order} | {failed} |")
    lines += ["", "Pass rate by tag: " + ", ".join(f"{t} {v}" for t, v in scen["by_tag"].items()), "",
              f"## Retrieval ({ret['hybrid']['n']} menu-style queries with a knowledge-base answer)", "",
              "| channel | hit@1 | hit@3 | hit@5 | MRR |", "|---|---|---|---|---|"]
    for mode in ("dense", "keyword", "hybrid"):
        m = ret[mode]
        lines.append(f"| {mode} | {m['hit@1']} | {m['hit@3']} | {m['hit@5']} | {m['mrr']} |")
    lines += ["", "Hybrid misses at rank 1: " + ("; ".join(f"{x['query']} -> {x['top3']} (expected {x['expected']})"
                                                       for x in ret["hybrid"]["misses"]) or "none"), "",
              "## USDA FNDDS reference check (per 100 g, typical estimate)", "",
              f"Median absolute kcal error {fnd['median_abs_kcal_error_pct']}%, protein {fnd['median_abs_protein_error_pct']}%. "
              f"FNDDS value inside MenuSnap's low-high range for {fnd['fndds_within_range']} dishes. "
              f"MenuSnap is higher than FNDDS for {fnd['over_estimates']}/{len(fnd['rows'])} dishes.", "",
              "| dish | FNDDS food | ours kcal | FNDDS kcal | kcal error | FNDDS in our range | ours protein | FNDDS protein |",
              "|---|---|---|---|---|---|---|---|"]
    for r in fnd["rows"]:
        lines.append(f"| {r['dish']} | {r['fndds']} ({r['fdc_id']}) | {r['ours_kcal_100g']} | {r['fndds_kcal_100g']} | "
                     f"{r['kcal_error_pct']:+d}% | {'yes' if r['fndds_in_our_range'] else 'no'} | {r['ours_protein_100g']} | {r['fndds_protein_100g']} |")
    lines += ["", "Notes: FNDDS describes a generic US version of each dish; restaurant portions and oil vary. "
                  "Soups are compared per 100 g as served, and MenuSnap counts only the broth it assumes you drink, "
                  "so soup errors are partly a definition difference."]
    return "\n".join(lines) + "\n"


def main() -> dict:
    scen, ret, fnd = eval_scenarios(), eval_retrieval(), eval_fndds()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "offline_results.json").write_text(json.dumps({"scenarios": scen, "retrieval": ret, "fndds": fnd},
                                                             ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (RESULTS / "offline_results.md").write_text(to_markdown(scen, ret, fnd), encoding="utf-8")
    print(f"Scenarios: {scen['passed']}/{scen['total']} pass")
    for mode in ("dense", "keyword", "hybrid"):
        print(f"Retrieval {mode}: {ret[mode]}"[:120])
    print(f"FNDDS: median |kcal error| {fnd['median_abs_kcal_error_pct']}%, in range {fnd['fndds_within_range']}")
    print("Wrote eval/results/offline_results.md")
    return {"scenarios": scen, "retrieval": ret, "fndds": fnd}


if __name__ == "__main__":
    try:  # Windows consoles default to cp1252, which cannot print Chinese dish names
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):  # not a reconfigurable text stream: keep it as is
        pass
    main()
