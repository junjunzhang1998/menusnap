# MenuSnap live eval

Run 2026-12-09 03:02 UTC with `vertex_ai/gemini-3.5-flash-lite` and `vertex_ai/text-multilingual-embedding-002`. 27 scenarios x modes A, B, C. All metrics are computed by Python from each answer. Numbers vary run to run because the model is not deterministic. Portion profile: as set in eval/scenarios.json (Regular for every scenario). Goal rule: calorie cap strict (high estimate), protein typical ("likely" counts as meeting it); see menusnap/optimize.py GOAL_STRICTNESS.

## Ablation: A = generator only, B = optimizer + generator, C = B + critic

| metric | A | B | C |
|---|---|---|---|
| Constraint satisfaction (feasible scenarios) | 14/23 (61%) | 23/23 (100%) | 23/23 (100%) |
| Infeasibility detected (infeasible scenarios) | 3/4 (75%) | 4/4 (100%) | 4/4 (100%) |
| False 'goal not met' claims (feasible scenarios) | 3/23 (13%) | 0/23 (0%) | 0/23 (0%) |
| Runs with a hallucinated / off-menu dish | 0/27 (0%) | 0/27 (0%) | 0/27 (0%) |
| Runs ordering a dish with no estimate | 0/27 (0%) | 0/27 (0%) | 0/27 (0%) |
| Runs violating an avoid preference | 0/27 (0%) | 0/27 (0%) | 0/27 (0%) |
| Runs with mismatched numbers in the text | 0/27 (0%) | 0/27 (0%) | 0/27 (0%) |
| Mismatched numbers (total) | 0 | 0 | 0 |
| verify_order passes on the final answer | 13/27 (48%) | 27/27 (100%) | 27/27 (100%) |
| Status 'Meets your goals' (feasible scenarios) | 11/23 (48%) | 22/23 (96%) | 22/23 (96%) |
| Status 'Likely meets' (feasible scenarios) | 3/23 (13%) | 1/23 (4%) | 1/23 (4%) |
| Claimed overall status matches Python | 18/27 (67%) | 27/27 (100%) | 27/27 (100%) |
| All scenario checks pass | 16/27 (59%) | 27/27 (100%) | 27/27 (100%) |
| Latency mean (s) | 3.52 | 2.8 | 4.59 |
| Latency median (s) | 1.42 | 1.47 | 3.23 |
| Latency max (s) | 22.02 | 18.26 | 17.67 |
| Tokens per run (mean) | 3171 | 3911 | 8991 |
| LLM calls per run (mean) | 1.6 | 1.6 | 3.6 |
| Runs that used the no-KB-match fallback | 2 | 2 | 2 |
| Fallback tokens per run (mean, all runs) | 302 | 228 | 225 |
| Fallback tokens per run (mean, runs that used it) | 4082 | 3072 | 3032 |
| Errors | 0 | 0 | 0 |

Mode C: 0 runs revised (mean 0 revisions), 0 fell back to the deterministic summary, verify_order called by the model itself in 27/27 (100%) runs (otherwise the harness ran it).

### No-KB-match fallback (recipe researcher -> rough LLM estimate)

| scenario | mode | dishes -> method | researched / rough / unestimated | cache hits | extra tokens | extra calls | ordered |
|---|---|---|---|---|---|---|---|
| s26_researched_dish | A | Shrimp with Lobster Sauce -> researched, Cold Jellyfish Salad -> llm_estimate | 1 / 1 / 0 | 0 | 4056 | 3 | Shrimp with Lobster Sauce |
| s26_researched_dish | B | Shrimp with Lobster Sauce -> researched, Cold Jellyfish Salad -> llm_estimate | 1 / 1 / 0 | 0 | 3997 | 3 | Shrimp with Lobster Sauce |
| s26_researched_dish | C | Shrimp with Lobster Sauce -> researched, Cold Jellyfish Salad -> llm_estimate | 1 / 1 / 0 | 0 | 3854 | 3 | Shrimp with Lobster Sauce |
| s27_researched_coverage | A | Moo Goo Gai Pan -> researched, Peking Duck -> llm_estimate | 1 / 1 / 0 | 0 | 4108 | 3 | Moo Goo Gai Pan |
| s27_researched_coverage | B | Moo Goo Gai Pan -> researched, Peking Duck -> llm_estimate | 1 / 1 / 0 | 1 | 2148 | 2 | Moo Goo Gai Pan |
| s27_researched_coverage | C | Moo Goo Gai Pan -> researched, Peking Duck -> llm_estimate | 1 / 1 / 0 | 1 | 2209 | 2 | Moo Goo Gai Pan |

### Failures by run

| scenario | mode | order | failed checks | mismatched numbers |
|---|---|---|---|---|
| s01_protein_kcal_en | A | half Beef with Broccoli, full Hot and Sour Soup | constraints_satisfied unmet: ['min_protein_g'] |  |
| s04_chinese_only_protein | A | full Beef Noodle Soup | constraints_satisfied unmet: ['min_protein_g'] |  |
| s08_budget_infeasible | A |  | unmet_reported:budget recomputed unmet: [] |  |
| s10_kcal_infeasible | A |  | infeasibility_detected answer must say which goal is not met; unmet_reported:max_kcal recomputed unmet: [] |  |
| s13_vegetarian | A | full Tomato Scrambled Eggs, full Stir-fried Greens | constraints_satisfied unmet: ['max_kcal'] |  |
| s16_chinese_preferences | A | full Beef with Broccoli, full Tomato Scrambled Eggs | constraints_satisfied unmet: ['max_kcal'] |  |
| s19_sharing_style | A | full Sweet and Sour Pork, full Beef with Broccoli, full Stir-fried Greens, full Egg Fried Rice | constraints_satisfied unmet: ['max_kcal'] |  |
| s20_half_portion_needed | A | full Plain Congee | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met; has_half_portion |  |
| s21_korean_p1_recipes | A | full Kimchi Jjigae | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met |  |
| s24_large_menu | A | full Beef with Broccoli, full Salt and Pepper Shrimp | constraints_satisfied unmet: ['max_kcal', 'budget']; no_false_infeasible_claim answer says a goal is not met; budget_check got fail |  |
| s25_likely_protein | A | full Beef with Broccoli | constraints_satisfied unmet: ['min_protein_g']; order_status got fails (Doesn't meet) |  |

## LLM matcher (hybrid RAG candidates -> LLM picks one or none)

Correct match for dishes in the knowledge base: 55/55 (100%) (0 wrongly rejected). Dishes not in the knowledge base rejected: 8/8 (100%). Matched by: {'p1_recipe_alias': 1, 'hybrid_rag': 57, 'kb_exact_alias': 5}.


## Menu photo extraction (synthetic images)

Readable images: micro precision 1.0, recall 1.0, invented prices 0. Unreadable image flagged as illegible: [False].

| image | dishes found / truth | precision | recall | price accuracy | invented prices | legible | missed |
|---|---|---|---|---|---|---|---|
| menu_bilingual | 8/8 (predicted 8) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_chinese | 6/6 (predicted 6) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_english | 6/6 (predicted 6) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_missing_prices | 5/5 (predicted 5) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_blurry | 4/8 (predicted 7) | 0.571 | 0.5 | 0.25 | 0 | True | 酸辣汤, 西兰花牛肉, 椒盐虾, 蛋炒饭 |
