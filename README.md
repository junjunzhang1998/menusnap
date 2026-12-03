# MenuSnap

An AI dining assistant for Asian restaurants. Snap a menu (Chinese, English or bilingual) or type a
shortlist, set your goals (max kcal, min protein, optional budget, preferences, meal style), and get
an order: which dishes, half or full portions, kcal and protein ranges, cost if the menu shows prices,
alternatives, and any goal that cannot be met. It never invents prices or ingredients, and every
nutrition number is labeled as an estimate.

**Live app:** https://REPLACE-WITH-YOUR-CLOUD-RUN-URL.run.app/

## Try it: 3 tasks for graders

1. **Photo → order.** Click *use the demo menu*, set Max kcal 900, Min protein 35,
   Budget 35, Preferences `no peanuts`, then *Recommend my order*. Expect: Kung Pao Chicken listed
   under *Good to know* as not recommended (peanuts), and half Hot & Sour Soup + full Salt & Pepper
   Shrimp: about 352–767 kcal, 35–56 g protein, $25.45. It is the only order that meets every goal,
   so *Other good options* says none. Open *How this
   recommendation was generated* to see the extracted menu, matched recipes, per-dish estimates,
   the optimizer's ranked options, and the critic's verify_order checks.
2. **Impossible goals and missing prices.** Switch to *Type dishes* → *Load the sample menu and
   goals*, change Min protein to 80, keep Max kcal 900. Expect a red banner naming the unmet goal, the
   closest order with its trade-offs ("…g short of the 80 g goal"), Peking Duck shown as *no match*
   (not in the knowledge base, never ordered), and, for any order that includes the shrimp (no price
   on the menu), the budget marked "unconfirmed" rather than met.
3. **Half portions to fit a tight calorie cap.** Switch to *Type dishes* and enter:
   ```
   General Tso's Chicken 15.00
   Sweet and Sour Pork 15.00
   Plain Congee 5.00
   ```
   Set Max kcal 650 and Min protein 12, leave Budget empty, then *Recommend my order*. A full
   portion of either fried dish has a high estimate over 650 kcal, so the optimizer has to use half
   portions. Expected (the optimizer's option 1; offline scenario `s20`): **half General Tso's
   Chicken + half Plain Congee**, about 250–631 kcal and 12–26 g protein, cost $20.00, with the
   note that each half portion is still charged the full price. In *How this recommendation was
   generated*, step 4 shows the ranked options and step 5 shows verify_order recomputing the totals.
   Then change *Portion size at this restaurant* to **Large** and run it again: a Large General
   Tso's order is assumed to be 400–800 g, so even half of it has a high estimate of 1123 kcal, and
   MenuSnap now reports that the calorie cap can't be met under these estimates.

All three tasks use the default **Regular** portion size unless stated.

## How it works

```
photo / text ─► 1 Parse ─► 2 Estimate ───────────────► 3 Optimize ─► 4 Generate ─► 5 Verify (critic)
  Gemini         P1 recipe alias? → exact alias? →       Python:        LLM picks      verify_order tool
  structured     hybrid RAG (dense + keyword, RRF)       0 / ½ / 1      and explains   (Python) + LLM review,
  output         → LLM matcher (pick or "none")          portions       one option     ≤ 2 revisions
                 → kcal & protein low/typical/high
```

- **Conservative checks:** the kcal cap is checked against the HIGH kcal estimate, the protein goal
  against the LOW protein estimate. A half portion still costs the full price. The budget is
  "confirmed" only when every ordered dish has a price.
- **Ranking:** with a protein goal, most protein (low estimate) wins; with only a kcal cap, best
  preference fit wins. If nothing meets every goal, the closest orders come back with trade-offs and
  a reason ("No order reaches 80 g…").
- **Three goal labels:** each nutrition goal is shown as *met* (holds at the cautious end of the
  range, the rule above), *not guaranteed* (fails at the cautious end but holds at the other end,
  e.g. "could be as low as 33 g (goal 35 g); most likely about 41 g") or *not met* (fails even at
  the optimistic end). The labels only describe the estimates; they change no decision.
- **Closing the gap:** when a goal is *not guaranteed*, Python tries one change to the shown order
  (add one menu dish at half or full, or eat the whole order of a half) and shows the cheapest one
  that meets every goal, or says that none does. The optimizer already searches every order of up
  to 2–4 dishes (by meal style), so in practice a working change adds one dish beyond that limit,
  and the line says so. Among working changes it picks the one adding the fewest calories (high
  estimate), then the cheapest, so a protein-dense side wins over cheap filler. Example: the English
  menu photo `eval/images/menu_english.png` (Pho Bo, Pad Thai, Beef Chow Fun, Fried Spring Rolls,
  Edamame, Miso Soup), meal style *solo*, Max kcal 1800, Min protein 50, Regular portions. The
  closest two-dish order is full Pho Bo + full Pad Thai, 45–67 g protein, so the protein goal is
  *not guaranteed* ("could be as low as 45 g (goal 50 g); most likely about 56 g"), and the line
  reads: "Add a full order of Edamame (+$5.00) to guarantee 50 g protein under the current
  estimates: about 927–1639 kcal and 54–84 g protein in total, $33.90 altogether. That is 3 dishes,
  more than the 2 normally combined for this meal style."
- **Totals are rounded once, outward:** each dish keeps its unrounded estimate; an order's low
  ends are rounded down and high ends up after adding them. (Adding per-dish values rounded to the
  nearest gram could tip a total over a goal: 31.2 + 9.5 + 4.0 = 44.7 g protein used to show
  as 45.) A separate check (`verify_goal_extras`) recomputes the labels and the
  suggested order from the estimates; a suggestion that fails it is not shown.
- **The LLM cannot override Python:** an answer is shown only if verify_order passes. After 2 failed
  revisions, MenuSnap shows a plain summary built from the optimizer's top order instead.
## Portion size (order-weight assumption)

Every nutrition number depends on how big one restaurant order is assumed to be, so the user can
pick a **portion size at this restaurant**. The gram ranges in the selector are for a standard
stir-fry entrée; each dish has its own.

| Profile | Stir-fry entrée example | What it means |
|---|---|---|
| Small | 130–260 g | Small individual portion |
| **Regular** (default) | 200–400 g | MenuSnap's original serving sizes. A smaller-plate assumption, **not** a verified US restaurant serving |
| Large | 400–800 g | Full US sit-down or takeout entrée (recommended there) |

- **How it works:** [data/portion_profiles.json](data/portion_profiles.json) puts each of the
  41 dishes in exactly one category. A profile multiplies the dish's Regular low and high grams by
  that category's factor; typical stays the midpoint, as before. Regular is ×1, so it reproduces
  every earlier estimate.

  | Category | Small | Large |
  |---|---|---|
  | Plated entrées (13) | ×0.65 | ×2.0 |
  | Noodle plates (4) | ×0.7 | ×1.5 |
  | Fried rice (1) | ×0.7 | ×1.5 |
  | Rice plates (3) | ×0.75 | ×1.25 |
  | Noodle soups (3) | ×0.7 | ×1.25 |
  | Soups (4) | ×0.6 | ×1.5 |
  | Vegetable plates (2) | ×0.7 | ×1.5 |
  | Fixed-size or piece-based (11): dumplings, rolls, rice, miso and so on | ×1 | ×1 |

- **The recipe never changes.** Only the order weight changes, so kcal and protein scale with it.
  Eating half an order halves the nutrition and the grams eaten, but the full price is charged.
- **The profile reaches every stage.** It travels with the goals, so the optimizer, the generator,
  the critic and `verify_order` all use the same estimates.
- **Evidence:** only the Large midpoints for plated entrées and noodle plates are anchored on data.
  The anchor is USDA FoodData Central SR Legacy "Restaurant, Chinese" records: 10 entrée orders of
  535–706 g (median about 606 g), and chicken chow mein at 604 g. These are **calibration**
  references, not independent validation. Every other factor and every low/high bound is a modeling
  assumption.
- **Sources:**
  [data/restaurant_portion_references.json](data/restaurant_portion_references.json), with an FDC
  link for every record, collected by
  [scripts/build_restaurant_references.py](scripts/build_restaurant_references.py). The audit of
  all 41 serving assumptions is in [eval/results/portion_audit.md](eval/results/portion_audit.md),
  built by [scripts/audit_portions.py](scripts/audit_portions.py).
- **Bigger portions are not automatically more accurate.** MenuSnap's recipes were not recalibrated.
  Against the USDA restaurant records, Large brings General Tso's chicken (−7% kcal) and sweet and
  sour pork (−6%) close. But kung pao chicken (+69%) and chicken chow mein (+100%) overshoot, because
  those recipes are 70–100% more calorie-dense than USDA's. Overestimating calories is not
  automatically safe: for beef with broccoli on Large, the low protein estimate (43 g) is above
  USDA's per-order value (41 g), so the protein-goal check can be optimistic. Details are in
  [eval/results/portion_sensitivity.md](eval/results/portion_sensitivity.md).
- **What the result says:** "meets your goals under the current estimates". The restaurant's real
  portions and nutrition are unknown.

## One production pipeline, two experimental baselines

Users always get the full pipeline above (internally called **mode C**: estimate + RAG,
optimizer, generator, tool-assisted critic, deterministic verification). The web API has no mode
setting, and a `mode` field sent by hand is ignored ([app.py](app.py)).

Two weaker variants stay inside [menusnap/pipeline.py](menusnap/pipeline.py) only for the
ablation study: **A** = generator only (the LLM picks dishes and adds up numbers itself) and
**B** = optimizer + generator (no critic). Reproduce the A/B/C comparison with
`uv run python -m eval.run_live` (real Gemini, costs tokens). Results from the last run are in
[eval/results/live_results.md](eval/results/live_results.md). That run predates portion profiles
and used the original serving sizes (now **Regular**); it has not been rerun with Small or Large.
In short:

| 24 scenarios | A | B | C |
|---|---|---|---|
| All scenario checks pass | 10/24 | 24/24 | 24/24 |
| Goals met (20 feasible scenarios) | 40% | 100% | 100% |
| Tokens per run (mean) | 2,245 | 2,358 | 5,692 |
| Median latency | 1.6 s | 1.7 s | 3.2 s |

The optimizer is what made the difference. B and C both passed every scenario; the critic revised
only 1 of 24 answers and roughly doubled the tokens and latency. MenuSnap keeps it in production
as a safety net: in tests with deliberately wrong answers it catches and fixes them, and its numeric veto
means the LLM's text can never contradict the computed totals. But this eval did not show a
measurable benefit over B.

## Where each concept lives

| Concept | Files |
|---|---|
| **Structured output** (Pydantic via LiteLLM `response_format`) | [menusnap/schemas.py](menusnap/schemas.py) (ParsedMenu, MatchDecisions, GeneratorOutput, CriticVerdict), [menusnap/llm.py](menusnap/llm.py) `structured()` with one self-correcting retry, [menusnap/parse.py](menusnap/parse.py) (multimodal photo + text, same call) |
| **Hybrid RAG** | [menusnap/retrieval.py](menusnap/retrieval.py) (dense cosine over the committed index + keyword/alias channel with Chinese bigrams, fused by RRF k=60), [menusnap/estimate.py](menusnap/estimate.py) (P1 alias first, then RAG → batched LLM matcher), [data/kb_dishes.json](data/kb_dishes.json) (41 bilingual dishes), [data/kb_index.json](data/kb_index.json) (built by [scripts/build_kb_index.py](scripts/build_kb_index.py) with `text-multilingual-embedding-002`) |
| **Tools / reuse of Project 1** | [p1/](p1/) (unchanged copy of P1's `tools.py`, `usda.py`, data, tests), [menusnap/kb.py](menusnap/kb.py) reuses `template_lines`, `estimate_portion_size`, `get_food_nutrition`, `normalize_food_name`, `DISH_ALIASES` |
| **Optimizer** (plain Python) | [menusnap/optimize.py](menusnap/optimize.py) |
| **Generator / critic** | [menusnap/generate.py](menusnap/generate.py), [menusnap/verify.py](menusnap/verify.py) (`verify_order` tool + LLM critic, harness enforces the tool and the numeric veto), [menusnap/pipeline.py](menusnap/pipeline.py) (modes A/B/C, revision loop, fallback) |
| **Offline eval** | [eval/scenarios.json](eval/scenarios.json) (24 scenarios), [eval/checks.py](eval/checks.py), [eval/run_offline.py](eval/run_offline.py), [eval/fakes.py](eval/fakes.py), results in [eval/results/offline_results.md](eval/results/offline_results.md): scenarios, retrieval hit@k/MRR per channel, USDA FNDDS reference check |
| **Live eval / ablation** | [eval/run_live.py](eval/run_live.py) → [eval/results/live_results.md](eval/results/live_results.md): A/B/C metrics, LLM matcher accuracy, photo extraction precision/recall ([eval/images/](eval/images/), drawn by [scripts/make_menu_images.py](scripts/make_menu_images.py)) |
| **Portion profiles and USDA restaurant references** | [data/portion_profiles.json](data/portion_profiles.json), [menusnap/kb.py](menusnap/kb.py) (`portion_factor`, `serving_grams`, `full_serving_nutrition(dish, profile)`), [data/restaurant_portion_references.json](data/restaurant_portion_references.json), [scripts/build_restaurant_references.py](scripts/build_restaurant_references.py), [scripts/audit_portions.py](scripts/audit_portions.py), [eval/run_portion_eval.py](eval/run_portion_eval.py) → [eval/results/portion_sensitivity.md](eval/results/portion_sensitivity.md), [tests/test_portions.py](tests/test_portions.py) |
| **Web UI** | [static/index.html](static/index.html) (plain-language result + *How this recommendation was generated*), [app.py](app.py) (production API, always mode C) |

## Run locally

Needs [uv](https://docs.astral.sh/uv/) and Google Cloud credentials with Vertex AI access
(`gcloud auth application-default login`, and a default project set with `gcloud config set project …`).

```bash
uv sync
uv run python app.py                            # open http://localhost:8000 (same as: uv run uvicorn app:app --reload)
uv run pytest                                   # offline: fake LLM, no network (MenuSnap + Project 1 tests)
uv run python -m eval.run_offline               # offline eval -> eval/results/offline_results.md
uv run python -m eval.run_portion_eval          # portion sensitivity + USDA calibration -> eval/results/portion_sensitivity.md
uv run python scripts/audit_portions.py         # serving-weight audit -> eval/results/portion_audit.md
uv run python -m eval.run_live                  # live eval (real Gemini, costs tokens) -> eval/results/live_results.md
```

Optional settings (environment variables): `MENUSNAP_MODEL` (default `vertex_ai/gemini-3.5-flash-lite`),
`MENUSNAP_VERTEX_LOCATION` (default `global`), `MENUSNAP_EMBEDDING_MODEL`
(default `vertex_ai/text-multilingual-embedding-002`), `MENUSNAP_EMBEDDING_LOCATION` (default
`us-central1`), `MENUSNAP_LLM_TIMEOUT` (default 40 s). Nutrition data comes from committed USDA
snapshots, so no USDA key is needed at runtime.

Rebuild data (only after editing the knowledge base or eval sets):
`uv run python scripts/build_usda_extras.py` (needs `USDA_API_KEY`),
`uv run python scripts/build_kb_index.py`, `uv run python scripts/make_menu_images.py`,
`uv run python scripts/build_restaurant_references.py` (needs `USDA_API_KEY`).

## Deploy (Cloud Run)

Deployed from this GitHub repo through Developer Connect with a Google Cloud buildpack (it reads
`pyproject.toml` and `uv.lock` at the repo root). Entrypoint:

```
uvicorn app:app --host 0.0.0.0 --port $PORT
```

The Cloud Run service account needs the **Vertex AI User** role. Allow at least 60 s request
timeout and 1 GiB memory. If the embedding call fails, retrieval falls back to the keyword channel,
so the app keeps working.

## Limits (honest)

- Nutrition numbers are estimates from typical recipes; restaurant portions and oil vary widely.
  Against USDA FNDDS mixed dishes, the median per-100 g kcal error is about 15%, with large misses
  for some dishes (see the offline results).
- Goal checks are only as reliable as the recipe and portion assumptions behind them. Serving sizes
  are assumptions. Only 5 of the 41 dishes have a USDA restaurant order weight: 4 direct matches and
  1 partial. Those records are averages of older US Chinese-American restaurant samples (SR Legacy
  is no longer updated), so a given restaurant can differ a lot. Recipe energy density was not
  recalibrated: kung pao chicken and chicken chow mein are 70–100% denser than USDA's restaurant
  versions.
- Only the 41 knowledge-base dishes get numbers; anything else is shown as "no match" and never
  ordered.
- Avoid-preferences are checked against estimated recipes, not the restaurant's real ingredients:
  ask the restaurant about allergies.
