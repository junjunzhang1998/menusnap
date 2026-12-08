"""Live eval with the real model (Vertex AI Gemini via LiteLLM). Costs tokens; needs gcloud ADC.

1. Ablation: every scenario in eval/scenarios.json through modes A, B and C. Metrics are computed
   by Python from each answer (eval/checks.py and verify_order), never by asking an LLM.
2. LLM matcher: the menu-style names in eval/retrieval_queries.json, including dishes that are
   not in the knowledge base (the matcher should say "none").
3. Extraction: the synthetic menu photos in eval/images against ground_truth.json.

Writes eval/results/live_results.md and live_results.json.
Run:  uv run python -m eval.run_live              (everything)
      uv run python -m eval.run_live --modes C --limit 5 --skip-matcher --skip-extraction
"""

import argparse
import json
import statistics
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.checks import run_checks, says_infeasible, scenario_dishes, scenario_fallback, scenario_goals  # noqa: E402
from eval.extraction import score_extraction  # noqa: E402
from menusnap.estimate import match_and_estimate  # noqa: E402
from menusnap.llm import EMBEDDING_MODEL, LLM, MODEL, Trace, VertexEmbedder  # noqa: E402
from menusnap.parse import parse_menu  # noqa: E402
from menusnap.pipeline import run  # noqa: E402
from menusnap.schemas import Dish  # noqa: E402

EVAL_DIR = ROOT / "eval"
RESULTS = EVAL_DIR / "results"


def one_run(llm, embedder, scenario: dict, mode: str) -> dict:
    start = time.perf_counter()
    try:
        result = run(llm, embedder, scenario_goals(scenario), mode=mode, dishes=scenario_dishes(scenario),
                     fallback=scenario_fallback(scenario))
        error = None
    except Exception as e:  # keep going; an error is a result too
        result, error = {"status": "error", "message": f"{type(e).__name__}: {e}"}, traceback.format_exc(limit=2)
    seconds = round(time.perf_counter() - start, 2)
    checks = run_checks(scenario, result)
    rec = result.get("recommendation") or {}
    est = {e["dish_id"]: e for e in result.get("estimates", [])}
    ordered = [i["dish_id"] for i in rec.get("items", [])]
    critic = result.get("critic") or {}
    expected = scenario["expect"]["status"]
    mism = (result.get("metrics") or {}).get("mismatched_numbers", [])
    return {
        "scenario": scenario["id"], "mode": mode, "expected": expected, "tags": scenario["tags"],
        "status": result.get("status"), "error": error or (result.get("message") if result.get("status") != "ok" else None),
        "seconds": seconds, "tokens": (result.get("trace") or {}).get("total_tokens", 0),
        "llm_calls": (result.get("trace") or {}).get("llm_calls", 0),
        # Extra cost of the no-KB-match fallback (researcher + rough estimate) in this run.
        "fallback": result.get("fallback") or {},
        "fallback_tokens": (result.get("fallback") or {}).get("tokens", 0),
        "estimated_by": {e["name_en"]: e.get("method") for e in result.get("estimates", []) if not e.get("kb_id")},
        "order": [(i["name_en"], i["portion_label"]) for i in rec.get("items", [])],
        "unmet": rec.get("unmet"),
        "order_status": rec.get("order_status"),
        "claimed_status": (rec.get("claims") or {}).get("overall"),
        "constraints_satisfied": expected == "feasible" and result.get("status") == "ok" and not rec.get("unmet"),
        "infeasibility_detected": expected == "infeasible" and says_infeasible(result),
        "false_infeasible_claim": expected == "feasible" and says_infeasible(result),
        "hallucinated_dish": bool((result.get("metrics") or {}).get("hallucinated_dish_ids")) or
                             bool((result.get("metrics") or {}).get("off_menu_named")),
        "ordered_unestimated_dish": any(i in est and not est[i].get("full_serving") for i in ordered),
        "ordered_fallback_dish": [est[i]["name_en"] for i in ordered if i in est and est[i].get("method") in ("researched", "llm_estimate")],
        "avoid_violation": any(not c["passed"] for c in critic.get("checks", []) if c["name"] == "respects_avoid_preferences"),
        "mismatched_numbers": mism,
        "verify_passed": critic.get("passed"),
        "all_checks_pass": all(c["passed"] for c in checks),
        "failed_checks": [f"{c['name']} {c['detail']}".strip() for c in checks if not c["passed"]],
        "revisions": critic.get("revisions"),
        "fallback_used": critic.get("fallback_used"),
        "tool_called_by_model": all(r["tool"]["called_by_model"] for r in critic.get("rounds", [])) if critic.get("rounds") else None,
        "explanation": rec.get("explanation"),
    }


def rate(rows, key, cond=lambda r: True):
    sel = [r for r in rows if cond(r)]
    return (sum(bool(r[key]) for r in sel), len(sel))


def summarize(rows: list[dict]) -> dict:
    out = {}
    for mode in sorted({r["mode"] for r in rows}):
        rs = [r for r in rows if r["mode"] == mode]
        secs = sorted(r["seconds"] for r in rs)
        feas = lambda r: r["expected"] == "feasible"  # noqa: E731
        infeas = lambda r: r["expected"] == "infeasible"  # noqa: E731
        out[mode] = {
            "runs": len(rs),
            "errors": sum(r["status"] not in ("ok",) for r in rs),
            "constraint_satisfaction": rate(rs, "constraints_satisfied", feas),
            "infeasibility_detection": rate(rs, "infeasibility_detected", infeas),
            "false_infeasible_claims": rate(rs, "false_infeasible_claim", feas),
            "hallucinated_dish_runs": rate(rs, "hallucinated_dish"),
            "ordered_unestimated_dish_runs": rate(rs, "ordered_unestimated_dish"),
            "avoid_violation_runs": rate(rs, "avoid_violation"),
            "runs_with_mismatched_numbers": (sum(bool(r["mismatched_numbers"]) for r in rs), len(rs)),
            "mismatched_numbers_total": sum(len(r["mismatched_numbers"]) for r in rs),
            "verify_passed": rate(rs, "verify_passed"),
            "status_meets": rate([dict(r, x=r["order_status"] == "meets") for r in rs], "x", feas),
            "status_likely": rate([dict(r, x=r["order_status"] == "likely") for r in rs], "x", feas),
            "claimed_status_matches": rate([dict(r, x=r["claimed_status"] == r["order_status"]) for r in rs], "x"),
            "all_scenario_checks_pass": rate(rs, "all_checks_pass"),
            "latency_mean_s": round(statistics.mean(secs), 2),
            "latency_p50_s": secs[len(secs) // 2],
            "latency_max_s": secs[-1],
            "tokens_mean": round(statistics.mean(r["tokens"] for r in rs)),
            "llm_calls_mean": round(statistics.mean(r["llm_calls"] for r in rs), 1),
            "kb_fallback_runs": sum(bool(r["fallback"].get("attempted")) for r in rs),
            "fallback_tokens_mean": round(statistics.mean(r["fallback_tokens"] for r in rs)),
            "fallback_tokens_mean_when_used": round(statistics.mean([r["fallback_tokens"] for r in rs if r["fallback"].get("attempted")] or [0])),
        }
        if mode == "C":
            out[mode]["revisions_mean"] = round(statistics.mean(r["revisions"] or 0 for r in rs), 2)
            out[mode]["runs_revised"] = sum(bool(r["revisions"]) for r in rs)
            out[mode]["fallback_runs"] = sum(bool(r["fallback_used"]) for r in rs)
            out[mode]["tool_called_by_model"] = rate(rs, "tool_called_by_model")
    return out


def eval_matcher(llm, embedder) -> dict:
    queries = json.loads((EVAL_DIR / "retrieval_queries.json").read_text(encoding="utf-8"))["queries"]
    rows = []
    for start in range(0, len(queries), 8):
        batch = queries[start:start + 8]
        dishes = [Dish(id=f"d{i + 1}", name_original=q["name_original"], name_en=q["name_en"]) for i, q in enumerate(batch)]
        trace = Trace()
        recs = match_and_estimate(dishes, llm, embedder, trace)
        for d, q in zip(dishes, batch):
            got = (recs[d.id].get("estimate") or {}).get("kb_id")
            rows.append({"query": q["name_en"], "original": q["name_original"], "expected": q["expected"], "got": got,
                         "method": recs[d.id]["method"], "correct": got == q["expected"]})
    pos = [r for r in rows if r["expected"]]
    neg = [r for r in rows if not r["expected"]]
    return {
        "rows": rows,
        "positive_accuracy": (sum(r["correct"] for r in pos), len(pos)),
        "positive_rejected": sum(r["got"] is None for r in pos),
        "negative_rejection": (sum(r["got"] is None for r in neg), len(neg)),
        "by_method": {m: sum(r["method"] == m for r in rows) for m in {r["method"] for r in rows}},
    }


def eval_extraction(llm) -> dict:
    gt = json.loads((EVAL_DIR / "images" / "ground_truth.json").read_text(encoding="utf-8"))["images"]
    rows = []
    for name, info in gt.items():
        trace = Trace()
        start = time.perf_counter()
        try:
            dishes, parsed, warnings = parse_menu(llm, trace, image=(EVAL_DIR / "images" / info["file"]).read_bytes(), mime="image/png")
            pred = [d.model_dump() for d in dishes]
            legible, issues = parsed.legible, parsed.issues
        except Exception as e:
            pred, legible, issues = [], None, [f"error: {e}"]
        score = score_extraction(pred, info["dishes"])
        rows.append({"image": name, "expected_legible": info["legible"], "legible": legible, "issues": issues,
                     "seconds": round(time.perf_counter() - start, 2), "tokens": trace.summary()["total_tokens"], **score})
    readable = [r for r in rows if r["expected_legible"]]
    return {
        "rows": rows,
        "micro_precision": round(sum(r["matched"] for r in readable) / max(1, sum(r["predicted"] for r in readable)), 3),
        "micro_recall": round(sum(r["matched"] for r in readable) / max(1, sum(r["truth"] for r in readable)), 3),
        "invented_prices": sum(r["invented_prices"] for r in readable),
        "unreadable_flagged": [r["legible"] is False for r in rows if not r["expected_legible"]],
    }


def fmt(pair) -> str:
    n, d = pair
    return f"{n}/{d}" + (f" ({100 * n / d:.0f}%)" if d else "")


def to_markdown(meta, summary, rows, matcher, extraction) -> str:
    L = ["# MenuSnap live eval", "",
         f"Run {meta['when']} with `{meta['model']}` and `{meta['embedding_model']}`. "
         f"{meta['scenarios']} scenarios x modes {', '.join(meta['modes'])}. All metrics are computed by Python from "
         "each answer. Numbers vary run to run because the model is not deterministic. Portion profile: as set "
         "in eval/scenarios.json (Regular for every scenario). Goal rule: calorie cap strict (high estimate), protein "
         "typical (\"likely\" counts as meeting it); see menusnap/optimize.py GOAL_STRICTNESS.", ""]
    if summary:
        modes = sorted(summary)
        L += ["## Ablation: A = generator only, B = optimizer + generator, C = B + critic", "",
              "| metric | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
        def row(label, key, f=fmt):
            L.append(f"| {label} | " + " | ".join(f(summary[m][key]) if key in summary[m] else "–" for m in modes) + " |")
        row("Constraint satisfaction (feasible scenarios)", "constraint_satisfaction")
        row("Infeasibility detected (infeasible scenarios)", "infeasibility_detection")
        row("False 'goal not met' claims (feasible scenarios)", "false_infeasible_claims")
        row("Runs with a hallucinated / off-menu dish", "hallucinated_dish_runs")
        row("Runs ordering a dish with no estimate", "ordered_unestimated_dish_runs")
        row("Runs violating an avoid preference", "avoid_violation_runs")
        row("Runs with mismatched numbers in the text", "runs_with_mismatched_numbers")
        row("Mismatched numbers (total)", "mismatched_numbers_total", str)
        row("verify_order passes on the final answer", "verify_passed")
        row("Status 'Meets your goals' (feasible scenarios)", "status_meets")
        row("Status 'Likely meets' (feasible scenarios)", "status_likely")
        row("Claimed overall status matches Python", "claimed_status_matches")
        row("All scenario checks pass", "all_scenario_checks_pass")
        row("Latency mean (s)", "latency_mean_s", str)
        row("Latency median (s)", "latency_p50_s", str)
        row("Latency max (s)", "latency_max_s", str)
        row("Tokens per run (mean)", "tokens_mean", str)
        row("LLM calls per run (mean)", "llm_calls_mean", str)
        row("Runs that used the no-KB-match fallback", "kb_fallback_runs", str)
        row("Fallback tokens per run (mean, all runs)", "fallback_tokens_mean", str)
        row("Fallback tokens per run (mean, runs that used it)", "fallback_tokens_mean_when_used", str)
        row("Errors", "errors", str)
        if "C" in summary:
            c = summary["C"]
            L += ["", f"Mode C: {c['runs_revised']} runs revised (mean {c['revisions_mean']} revisions), "
                      f"{c['fallback_runs']} fell back to the deterministic summary, verify_order called by the model "
                      f"itself in {fmt(c['tool_called_by_model'])} runs (otherwise the harness ran it)."]
        fb = [r for r in rows if r["fallback"].get("attempted")]
        if fb:
            L += ["", "### No-KB-match fallback (recipe researcher -> rough LLM estimate)", "",
                  "| scenario | mode | dishes -> method | researched / rough / unestimated | cache hits | extra tokens | extra calls | ordered |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in fb:
                f = r["fallback"]
                L.append(f"| {r['scenario']} | {r['mode']} | {', '.join(f'{k} -> {v}' for k, v in r['estimated_by'].items())} | "
                         f"{f.get('researched')} / {f.get('rough')} / {f.get('unestimated')} | {f.get('cache_hits')} | "
                         f"{r['fallback_tokens']} | {f.get('llm_calls')} | {', '.join(r['ordered_fallback_dish']) or '-'} |")
        L += ["", "### Failures by run", "", "| scenario | mode | order | failed checks | mismatched numbers |", "|---|---|---|---|---|"]
        for r in rows:
            if not r["all_checks_pass"] or r["mismatched_numbers"]:
                order = ", ".join(f"{p} {n}" for n, p in r["order"])
                L.append(f"| {r['scenario']} | {r['mode']} | {order} | {'; '.join(r['failed_checks']) or r.get('error') or ''} | {', '.join(r['mismatched_numbers'])} |")
    if matcher:
        L += ["", "## LLM matcher (hybrid RAG candidates -> LLM picks one or none)", "",
              f"Correct match for dishes in the knowledge base: {fmt(matcher['positive_accuracy'])} "
              f"({matcher['positive_rejected']} wrongly rejected). Dishes not in the knowledge base rejected: "
              f"{fmt(matcher['negative_rejection'])}. Matched by: {matcher['by_method']}.", ""]
        wrong = [r for r in matcher["rows"] if not r["correct"]]
        if wrong:
            L += ["| menu dish | expected | got | method |", "|---|---|---|---|"]
            L += [f"| {r['original']} / {r['query']} | {r['expected']} | {r['got']} | {r['method']} |" for r in wrong]
    if extraction:
        L += ["", "## Menu photo extraction (synthetic images)", "",
              f"Readable images: micro precision {extraction['micro_precision']}, recall {extraction['micro_recall']}, "
              f"invented prices {extraction['invented_prices']}. Unreadable image flagged as illegible: {extraction['unreadable_flagged']}.", "",
              "| image | dishes found / truth | precision | recall | price accuracy | invented prices | legible | missed |", "|---|---|---|---|---|---|---|---|"]
        for r in extraction["rows"]:
            L.append(f"| {r['image']} | {r['matched']}/{r['truth']} (predicted {r['predicted']}) | {r['precision']} | {r['recall']} | "
                     f"{r['price_accuracy']} | {r['invented_prices']} | {r['legible']} | {', '.join(r['missed'])} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="A,B,C")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--skip-matcher", action="store_true")
    ap.add_argument("--skip-extraction", action="store_true")
    args = ap.parse_args()

    llm, embedder = LLM(), VertexEmbedder()
    scenarios = json.loads((EVAL_DIR / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    if args.limit:
        scenarios = scenarios[:args.limit]
    modes = [m.strip().upper() for m in args.modes.split(",") if m.strip()]
    rows, summary = [], {}
    if not args.skip_ablation:
        jobs = [(s, m) for s in scenarios for m in modes]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for r in pool.map(lambda job: one_run(llm, embedder, *job), jobs):
                rows.append(r)
                print(f"{r['scenario']:<30} {r['mode']} checks={'pass' if r['all_checks_pass'] else 'FAIL'} "
                      f"mismatch={len(r['mismatched_numbers'])} {r['seconds']}s {r['tokens']} tok"
                      + (f" (fallback {r['fallback_tokens']} tok: {r['estimated_by']})" if r["fallback"].get("attempted") else ""))
        summary = summarize(rows)
    matcher = None if args.skip_matcher else eval_matcher(llm, embedder)
    extraction = None if args.skip_extraction else eval_extraction(llm)
    meta = {"when": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "model": MODEL,
            "embedding_model": EMBEDDING_MODEL, "scenarios": len(scenarios), "modes": modes}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "live_results.json").write_text(json.dumps({"meta": meta, "summary": summary, "runs": rows, "matcher": matcher,
                                                           "extraction": extraction}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (RESULTS / "live_results.md").write_text(to_markdown(meta, summary, rows, matcher, extraction), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("Wrote eval/results/live_results.md")


if __name__ == "__main__":
    try:  # Windows consoles default to cp1252, which cannot print Chinese dish names
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):  # not a reconfigurable text stream: keep it as is
        pass
    main()
