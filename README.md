# MenuSnap

Snap an Asian restaurant menu (Chinese, English or bilingual), set your calorie, protein and budget
goals, and get an order (dishes, half or full portions) with one clear status: *Meets your goals*,
*Likely meets* or *Doesn't meet*.

**Live app:** https://menusnap-git-410194130748.us-east1.run.app/

## How it works

1. **Parse.** Gemini reads the photo or typed text into a structured menu (names, translations, prices).
2. **Estimate.** Each dish is matched to a 41-dish bilingual recipe knowledge base with hybrid RAG
   plus an LLM matcher, giving low / typical / high kcal and protein. A dish with no match goes to a
   **recipe researcher** agent (Gemini + Google Search) that finds a typical recipe; Python totals it
   from the pinned USDA data (58 foods; confidence *medium*, tagged *researched*). If that fails, a
   rough LLM estimate is used (confidence *low*). A dish that fails both is never ordered.
3. **Optimize.** Plain Python tries every order of up to 2–4 dishes at 0 / ½ / 1 portions and ranks
   them by goal status, then margin. On a tie in status the cheaper order wins, unless the pricier
   one is clearly better on a goal (over 10% of the goal more protein or fewer kcal, and no worse
   on the other). The calorie cap is checked at the high estimate, protein at the typical one. An order with a rough (low-confidence) estimate is at best *Likely meets*.
4. **Generate.** An LLM picks one of the optimizer's options and explains it in 1–2 sentences.
5. **Verify.** A critic LLM calls the `verify_order` tool, which recomputes every number and status.
   The answer is shown only if it passes, with up to 2 revisions and then a plain fallback summary.

## Grader tasks

All three are also one-click cards on the start page, marked *Grader task*. They use the default
**Regular** portion size.

| # | Input | Expected result |
|---|---|---|
| 1 | Press *Demo* (the 24-dish bilingual photo 福满楼 Fortune House). Max kcal 900, Min protein 35, Budget 35, Preferences `no peanuts`. | **Meets your goals**: full Salted Edamame + full Salt & Pepper Shrimp, ~580 kcal (385–806), ~53 g protein (40–65), $28.45. *Good to know* lists Kung Pao Chicken and Dan Dan Noodles as avoided (peanuts). *Other options* has two more orders that meet every goal. Tap one to swap it in. |
| 2 | Type the 8 dishes in [static/sample_menu.txt](static/sample_menu.txt). Max kcal 900, Min protein **80**, Budget 30, `no peanuts`. | **Doesn't meet**: the closest order is full Salt & Pepper Shrimp + half Smashed Cucumber Salad + half Hot & Sour Soup, ~47 g protein ("short of the 80 g goal"). *Closing the gap* says no single change reaches 80 g. The cost box says "Can't confirm: no price for Salt & Pepper Shrimp". Peking Duck has no recipe match; the researcher can't total it (its wheat pancakes have no USDA entry), so it gets a rough estimate (tagged *rough estimate*) and is not chosen. |
| 3 | Type `General Tso's Chicken 15.00`, `Sweet and Sour Pork 15.00`, `Plain Congee 5.00` (one per line). Max kcal 650, Min protein 12, no budget. | **Meets your goals**: half General Tso's Chicken + half Plain Congee, ~422 kcal (250–631), ~19 g (12–26), $20.00. A full fried dish would go over the cap. Then switch portion size to **Large** and press *Send* with the box empty (it reuses the last menu): **Doesn't meet**, closest order a full Plain Congee (~4 g protein), because even half a Large General Tso's can reach 1,123 kcal. |

*How this was generated* (collapsed under each answer) shows the extracted menu, matched recipes,
per-dish estimates, the optimizer's ranked options and the critic's checks.

## Concepts → files

| Concept | Where |
|---|---|
| Structured output (Pydantic schemas via LiteLLM `response_format`, one self-correcting retry) | [menusnap/schemas.py](menusnap/schemas.py), [menusnap/llm.py](menusnap/llm.py), [menusnap/parse.py](menusnap/parse.py) |
| Multimodal input (menu photo + text in one call) | [menusnap/parse.py](menusnap/parse.py) |
| Hybrid RAG (dense embeddings + keyword/alias channel, fused with RRF) + LLM matcher | [menusnap/retrieval.py](menusnap/retrieval.py), [menusnap/estimate.py](menusnap/estimate.py), [data/kb_dishes.json](data/kb_dishes.json), [data/kb_index.json](data/kb_index.json), [scripts/build_kb_index.py](scripts/build_kb_index.py) |
| Tool calling (critic calls `verify_order`) | [menusnap/verify.py](menusnap/verify.py) |
| Built-in tool use (Google Search grounding) + structured output; 8 s timeout (15 s for a process's first call, warmed up in the background at startup), per-dish cache; the rough estimate retries once on a 5xx or rate limit | [menusnap/agents/researcher.py](menusnap/agents/researcher.py) |
| Multi-agent pipeline (KB matcher → recipe researcher → rough estimator, each with one job; Python does all nutrition math) | [menusnap/estimate.py](menusnap/estimate.py), [menusnap/agents/researcher.py](menusnap/agents/researcher.py), [menusnap/fallback.py](menusnap/fallback.py) |
| Generator–critic loop (reflection, ≤ 2 revisions, deterministic veto) | [menusnap/generate.py](menusnap/generate.py), [menusnap/verify.py](menusnap/verify.py), [menusnap/pipeline.py](menusnap/pipeline.py) |
| Evaluation (offline scenarios + retrieval metrics; live A/B/C ablation) | [eval/run_offline.py](eval/run_offline.py), [eval/run_live.py](eval/run_live.py), [eval/scenarios.json](eval/scenarios.json), [eval/checks.py](eval/checks.py), [eval/results/](eval/results/) |

**Other components:** the optimizer ([menusnap/optimize.py](menusnap/optimize.py)); reuse of
Project 1's nutrition tools ([p1/](p1/), [menusnap/kb.py](menusnap/kb.py)); portion-size profiles
([data/portion_profiles.json](data/portion_profiles.json)); web UI and API
([static/index.html](static/index.html), [app.py](app.py)).

## Evaluation

The live eval ran 27 scenarios with `gemini-3.5-flash-lite` on 2026-12-09
([eval/results/live_results.md](eval/results/live_results.md)). **A** = generator only,
**B** = optimizer + generator, **C** = B + critic (production).

| | A | B | C |
|---|---|---|---|
| Goals met (23 feasible scenarios) | 61% | 100% | 100% |
| All scenario checks pass | 16/27 | 27/27 | 27/27 |
| Tokens per run (mean) | 3,171 | 3,911 | 8,991 |
| Median latency | 1.4 s | 1.5 s | 3.2 s |

The no-KB-match fallback (scenarios s26, s27) adds about 3,900–4,100 tokens and 3 calls to a run
that uses it (about 2,200 and 2 calls when the researched recipe is already cached), and nothing to
the others. Moo Goo Gai Pan is researched in all three modes. The optimizer makes the difference. The critic revised no answers in this run, but it is kept as a
safety net, because its veto stops the text from contradicting the computed result. In the offline
eval (fake LLM, no network), all 54 scenario runs pass
([eval/results/offline_results.md](eval/results/offline_results.md)).

## Run locally

Needs [uv](https://docs.astral.sh/uv/) and Google Cloud credentials with Vertex AI access
(`gcloud auth application-default login`).

```bash
uv sync
uv run python app.py               # http://localhost:8000
uv run pytest                      # offline tests (fake LLM)
uv run python -m eval.run_live     # live A/B/C eval (real Gemini, costs tokens)
```

## Repo layout

```
app.py              FastAPI app (always the full pipeline)
menusnap/           parse, estimate, fallback, retrieval, optimize, generate, verify, pipeline
menusnap/agents/    recipe researcher (used only when a dish has no knowledge-base match)
static/             web UI, demo menu photo, sample menu
data/               recipe knowledge base, embedding index, portion profiles, USDA references
eval/               scenarios, offline + live eval, results
p1/                 Project 1 nutrition tools (unchanged copy)
scripts/            data builders and menu-image generator
tests/              pytest suite
docs/screenshots/   UI screenshots
```

**Limits:** all nutrition numbers are estimates from typical recipes and assumed portion sizes, not
measurements. Avoid-preferences are checked against estimated recipes, so ask the restaurant about
allergies.
