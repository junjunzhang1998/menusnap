# MenuSnap

An AI dining assistant for Asian restaurants. Snap a menu (Chinese, English or bilingual) or type a
shortlist, set your goals (max kcal, min protein, optional budget, preferences, meal style), and get
an order with one clear status (*Meets your goals*, *Likely meets* or *Doesn't meet*): which dishes,
half or full portions, typical kcal and protein with their ranges, cost if the menu shows prices, and,
collapsed below, alternatives and how the answer was worked out. It never invents prices or ingredients, and every
nutrition number is labeled as an estimate.

**Live app:** https://menusnap-git-410194130748.us-east1.run.app/

## Try it: 3 tasks for graders

Each task is also a one-click button on the start page (*Try an example*: 1, 2, 3), which fills in exactly the inputs below and sends them.

1. **Photo → order.** Press *🖼️ Demo* under the chat box, set Max kcal 900, Min protein 35,
   Budget 35, Preferences `no peanuts`, and press *Send* (button *1 · Menu photo → order*). The demo
   photo is a 24-dish bilingual menu (福满楼 Fortune House: cold starters, dim sum, soups, Sichuan,
   Cantonese, home-style dishes, noodles and rice). Your request shows up as a chat bubble with the
   menu thumbnail, and the answer arrives as the reply below it. Expect a green *Meets your goals* chip
   and full Salted Edamame + full Salt & Pepper Shrimp: about 580 kcal (range 385–806), about 53 g
   protein (range 40–65), $28.45. *Other options* (collapsed) shows two more orders that also meet
   every goal. Tap one to swap it into the answer. *Good to know* lists Kung Pao Chicken and Dan Dan
   Noodles as not recommended (peanuts). Open *How this was generated* to see the extracted menu,
   matched recipes, per-dish estimates, the optimizer's ranked options with their status, and the
   critic's verify_order checks. The two smaller buttons under the tasks run the same menu at
   800 kcal / 40 g / no pork (*Likely meets*: about 47 g typical protein, but the low end could dip
   to 36 g) and at 800 kcal / 80 g (*Doesn't meet*), so each status can be seen in one click.
2. **Impossible goals and missing prices.** Use the sample menu (the 8 typed dishes in
   [static/sample_menu.txt](static/sample_menu.txt)) with Max kcal 900, Min protein **80**, Budget 30
   and `no peanuts` (button *2 · Impossible goal + missing price*). Expect a red *Doesn't meet* chip, the protein
   box saying "About 47 g, short of the 80 g goal", and the closest order that still keeps the
   900 kcal cap (full Salt & Pepper Shrimp + half Smashed Cucumber Salad + half Hot & Sour Soup),
   with a *Closing the gap* line saying no single change would reach 80 g. Peking Duck is shown as
   *no match* in step 2 of *How this was generated* (not in the knowledge base, never ordered), and
   because the shrimp has no price on the menu the cost box says "Can't confirm: no price for Salt &
   Pepper Shrimp" rather than within budget.
3. **Half portions to fit a tight calorie cap.** Type these lines into the chat box (button
   *3 · Half portions under 650 kcal*):
   ```
   General Tso's Chicken 15.00
   Sweet and Sour Pork 15.00
   Plain Congee 5.00
   ```
   with Max kcal 650 and Min protein 12, Budget empty, then press *Send*. A full
   portion of either fried dish has a high estimate over 650 kcal, so the optimizer has to use half
   portions. Expected (the optimizer's option 1; offline scenario `s20`): **half General Tso's
   Chicken + half Plain Congee** (*Meets your goals*), about 422 kcal (range 250–631) and 19 g
   protein (range 12–26), cost $20.00; *Good to know* notes that each half portion is still charged
   the full price. In *How this was generated*, step 4 shows the ranked options and step 5 shows
   verify_order recomputing the totals. Then change the portion-size selector in the chat box
   (*Regular (200–400 g)*) to **Large** and press *Send* again: a Large General Tso's order is assumed to be 400–800 g, so even half of it has a
   high estimate of 1123 kcal (over the strict 650 kcal cap). No order meets both goals, so the chip
   says *Doesn't meet*, and the closest order is the one that keeps the cap: a full Plain Congee,
   about 4 g protein, short of the 12 g goal.

All three tasks use the default **Regular** portion size unless stated.

## How it works

```
photo / text ─► 1 Parse ─► 2 Estimate ───────────────► 3 Optimize ─► 4 Generate ─► 5 Verify (critic)
  Gemini         P1 recipe alias? → exact alias? →       Python:        LLM picks      verify_order tool
  structured     hybrid RAG (dense + keyword, RRF)       0 / ½ / 1      and explains   (Python) + LLM review,
  output         → LLM matcher (pick or "none")          portions       one option     ≤ 2 revisions
                 → kcal & protein low/typical/high
```

- **Goal status:** each nutrition goal gets a status under the current estimates (low / typical /
  high): *meets* when the typical estimate and the cautious end both pass (high kcal ≤ cap, low
  protein ≥ goal), *likely* when only the typical estimate passes, *fails* when the typical estimate
  fails. The order's status is the worst of its goals and is shown as one chip: *Meets your goals*,
  *Likely meets* or *Doesn't meet*. The cautious end is shown once, under the number, e.g. "Could dip
  to 33 g (goal 35 g)".
- **Strictness (config only, `GOAL_STRICTNESS` in [menusnap/optimize.py](menusnap/optimize.py)):**
  the calorie cap is *strict* (a *likely* cap counts as *fails*, so the high kcal estimate must be
  within the cap); protein is *typical* (*likely* is acceptable). A half portion still costs the full
  price. The budget is "confirmed" only when every ordered dish has a price; a known cost over the
  budget fails.
- **Ranking:** order status first, then (confirmed budget before unconfirmed) the margin on the
  typical values: the smaller of kcal headroom under the cap and protein over the goal, each relative
  to its goal; then preference fit and cost. With only a kcal cap, best preference fit and then the
  most food under the cap win. *infeasible* only when no order reaches an acceptable status on every
  goal; then the closest orders come back (fewest failed strict goals, then fewest failed goals, then
  the typical margin) with trade-offs and a reason ("No order reaches 80 g…").
- **Closing the gap:** only when the order's status is *Doesn't meet*, Python tries one change to the
  shown order (add one menu dish at half or full, or eat the whole order of a half) and shows the one
  that gives every goal an acceptable status, or says that none does. The optimizer already searches
  every order of up to 2–4 dishes (by meal style), so in practice a working change adds one dish
  beyond that limit, and the line says so. Among working changes it picks the one adding the fewest
  calories (high estimate), then the cheapest, so a protein-dense side wins over cheap filler.
  Example: the English menu photo `eval/images/menu_english.png` (Pho Bo, Pad Thai, Beef Chow Fun,
  Fried Spring Rolls, Edamame, Miso Soup), meal style *solo*, Max kcal 1800, Min protein 64, Regular
  portions. The closest two-dish order is full Pho Bo + full Pad Thai, about 56 g protein (range
  45–67), so the order doesn't meet the goal, and the line reads: "Add a full order of Edamame
  (+$5.00) to reach 64 g protein: the order would then likely meet your goals under the current
  estimates, about 927–1639 kcal and 54–84 g protein in total, $33.90 altogether. That is 3 dishes,
  more than the 2 normally combined for this meal style." (With a 50 g goal the same order is
  *Likely meets* and no line is shown.)
- **Totals are rounded once, outward:** each dish keeps its unrounded estimate; an order's low
  ends are rounded down and high ends up after adding them. (Adding per-dish values rounded to the
  nearest gram could tip a total over a goal: 31.2 + 9.5 + 4.0 = 44.7 g protein used to show
  as 45.) A separate check (`verify_goal_extras`) recomputes the status, the labels and the
  suggested order from the estimates; a suggestion that fails it is not shown.
- **Wording is checked too:** verify_order fails an answer whose claimed statuses (per goal and
  overall) differ from Python's, whose text calls a *likely* goal "met" or "guaranteed" or says the
  goals are met when they are not, or whose explanation is longer than 2 sentences.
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
- **What the result says:** "Meets your goals" / "Likely meets" / "Doesn't meet", always under the
  current estimates. The restaurant's real portions and nutrition are unknown.

## One production pipeline, two experimental baselines

Users always get the full pipeline above (internally called **mode C**: estimate + RAG,
optimizer, generator, tool-assisted critic, deterministic verification). The web API has no mode
setting, and a `mode` field sent by hand is ignored ([app.py](app.py)).

Two weaker variants stay inside [menusnap/pipeline.py](menusnap/pipeline.py) only for the
ablation study: **A** = generator only (the LLM picks dishes and adds up numbers itself) and
**B** = optimizer + generator (no critic). Reproduce the A/B/C comparison with
`uv run python -m eval.run_live` (real Gemini, costs tokens). Results from the last run
(2026-12-07, after the meets / likely / fails status levels) are in
[eval/results/live_results.md](eval/results/live_results.md). It uses the Regular profile and 25
scenarios: the original 24 plus `s25_likely_protein` (the bilingual eval menu, the old demo photo, at 800 kcal / 35 g, no pork, the
case that used to come back as infeasible). "Goals met" now means every goal reaches an acceptable
status (calorie cap strict, protein typical), so these numbers are not directly comparable with the
previous run, which used the old pass rule. In short:

| 25 scenarios | A | B | C |
|---|---|---|---|
| All scenario checks pass | 14/25 | 25/25 | 25/25 |
| Goals met (21 feasible scenarios) | 57% | 100% | 100% |
| ...of which *Meets your goals* / *Likely meets* | 8 / 4 | 20 / 1 | 20 / 1 |
| Claimed status matches Python | 60% | 100% | 100% |
| Tokens per run (mean) | 2,720 | 3,550 | 8,668 |
| Median latency | 1.4 s | 1.4 s | 2.9 s |

The optimizer is what made the difference. B and C both passed every scenario; in this run the
critic revised none of the 25 answers and more than doubled the tokens and latency (the status
fields added to the prompts raised B's and C's tokens compared with the previous run). MenuSnap keeps
the critic in production as a safety net: in tests with deliberately wrong answers it catches and
fixes them, and its veto (numbers, claimed statuses, status wording) means the LLM's text can never
contradict the computed result. But this eval did not show a measurable benefit over B.

## Where each concept lives

| Concept | Files |
|---|---|
| **Structured output** (Pydantic via LiteLLM `response_format`) | [menusnap/schemas.py](menusnap/schemas.py) (ParsedMenu, MatchDecisions, GeneratorOutput, CriticVerdict), [menusnap/llm.py](menusnap/llm.py) `structured()` with one self-correcting retry, [menusnap/parse.py](menusnap/parse.py) (multimodal photo + text, same call) |
| **Hybrid RAG** | [menusnap/retrieval.py](menusnap/retrieval.py) (dense cosine over the committed index + keyword/alias channel with Chinese bigrams, fused by RRF k=60), [menusnap/estimate.py](menusnap/estimate.py) (P1 alias first, then RAG → batched LLM matcher), [data/kb_dishes.json](data/kb_dishes.json) (41 bilingual dishes), [data/kb_index.json](data/kb_index.json) (built by [scripts/build_kb_index.py](scripts/build_kb_index.py) with `text-multilingual-embedding-002`) |
| **Tools / reuse of Project 1** | [p1/](p1/) (unchanged copy of P1's `tools.py`, `usda.py`, data, tests), [menusnap/kb.py](menusnap/kb.py) reuses `template_lines`, `estimate_portion_size`, `get_food_nutrition`, `normalize_food_name`, `DISH_ALIASES` |
| **Optimizer** (plain Python) | [menusnap/optimize.py](menusnap/optimize.py) |
| **Generator / critic** | [menusnap/generate.py](menusnap/generate.py), [menusnap/verify.py](menusnap/verify.py) (`verify_order` tool + LLM critic, harness enforces the tool and the numeric veto), [menusnap/pipeline.py](menusnap/pipeline.py) (modes A/B/C, revision loop, fallback) |
| **Offline eval** | [eval/scenarios.json](eval/scenarios.json) (25 scenarios), [eval/checks.py](eval/checks.py), [eval/run_offline.py](eval/run_offline.py), [eval/fakes.py](eval/fakes.py), results in [eval/results/offline_results.md](eval/results/offline_results.md): scenarios, retrieval hit@k/MRR per channel, USDA FNDDS reference check |
| **Live eval / ablation** | [eval/run_live.py](eval/run_live.py) → [eval/results/live_results.md](eval/results/live_results.md): A/B/C metrics, LLM matcher accuracy, photo extraction precision/recall ([eval/images/](eval/images/), drawn by [scripts/make_menu_images.py](scripts/make_menu_images.py)) |
| **Portion profiles and USDA restaurant references** | [data/portion_profiles.json](data/portion_profiles.json), [menusnap/kb.py](menusnap/kb.py) (`portion_factor`, `serving_grams`, `full_serving_nutrition(dish, profile)`), [data/restaurant_portion_references.json](data/restaurant_portion_references.json), [scripts/build_restaurant_references.py](scripts/build_restaurant_references.py), [scripts/audit_portions.py](scripts/audit_portions.py), [eval/run_portion_eval.py](eval/run_portion_eval.py) → [eval/results/portion_sensitivity.md](eval/results/portion_sensitivity.md), [tests/test_portions.py](tests/test_portions.py) |
| **Web UI** | [static/index.html](static/index.html) (a centered chat: example chips, your request as a bubble, the answer as the reply with one status chip, the order, three stat boxes and a 1–2 sentence explanation; *Other options*, *Good to know* and *How this was generated* collapsed; the composer with goals, photo and demo buttons stays at the bottom), [static/demo_menu.png](static/demo_menu.png) (the 24-dish demo photo, drawn by `scripts/make_menu_images.py --demo-only`), [app.py](app.py) (production API, always mode C) |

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
