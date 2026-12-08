# MenuSnap live eval

Run 2026-12-08 21:11 UTC with `vertex_ai/gemini-3.5-flash-lite` and `vertex_ai/text-multilingual-embedding-002`. 27 scenarios x modes A, B, C. All metrics are computed by Python from each answer. Numbers vary run to run because the model is not deterministic. Portion profile: as set in eval/scenarios.json (Regular for every scenario). Goal rule: calorie cap strict (high estimate), protein typical ("likely" counts as meeting it); see menusnap/optimize.py GOAL_STRICTNESS.

## Ablation: A = generator only, B = optimizer + generator, C = B + critic

| metric | A | B | C |
|---|---|---|---|
| Constraint satisfaction (feasible scenarios) | 13/23 (57%) | 23/23 (100%) | 23/23 (100%) |
| Infeasibility detected (infeasible scenarios) | 3/4 (75%) | 4/4 (100%) | 4/4 (100%) |
| False 'goal not met' claims (feasible scenarios) | 3/23 (13%) | 0/23 (0%) | 0/23 (0%) |
| Runs with a hallucinated / off-menu dish | 0/27 (0%) | 0/27 (0%) | 0/27 (0%) |
| Runs ordering a dish with no estimate | 0/27 (0%) | 0/27 (0%) | 0/27 (0%) |
| Runs violating an avoid preference | 0/27 (0%) | 0/27 (0%) | 0/27 (0%) |
| Runs with mismatched numbers in the text | 0/27 (0%) | 0/27 (0%) | 0/27 (0%) |
| Mismatched numbers (total) | 0 | 0 | 0 |
| verify_order passes on the final answer | 12/27 (44%) | 27/27 (100%) | 27/27 (100%) |
| Status 'Meets your goals' (feasible scenarios) | 8/23 (35%) | 21/23 (91%) | 21/23 (91%) |
| Status 'Likely meets' (feasible scenarios) | 5/23 (22%) | 2/23 (9%) | 2/23 (9%) |
| Claimed overall status matches Python | 16/27 (59%) | 27/27 (100%) | 27/27 (100%) |
| All scenario checks pass | 15/27 (56%) | 26/27 (96%) | 27/27 (100%) |
| Latency mean (s) | 3.04 | 2.87 | 5.53 |
| Latency median (s) | 1.49 | 1.54 | 3.51 |
| Latency max (s) | 13.15 | 12.23 | 17.32 |
| Tokens per run (mean) | 3162 | 3934 | 9459 |
| LLM calls per run (mean) | 1.6 | 1.6 | 3.7 |
| Runs that used the no-KB-match fallback | 2 | 2 | 2 |
| Fallback tokens per run (mean, all runs) | 292 | 240 | 304 |
| Fallback tokens per run (mean, runs that used it) | 3938 | 3236 | 4110 |
| Errors | 0 | 0 | 0 |

Mode C: 1 runs revised (mean 0.04 revisions), 0 fell back to the deterministic summary, verify_order called by the model itself in 27/27 (100%) runs (otherwise the harness ran it).

### No-KB-match fallback (recipe researcher -> rough LLM estimate)

| scenario | mode | dishes -> method | researched / rough / unestimated | cache hits | extra tokens | extra calls | ordered |
|---|---|---|---|---|---|---|---|
| s26_researched_dish | A | Shrimp with Lobster Sauce -> researched, Cold Jellyfish Salad -> llm_estimate | 1 / 1 / 0 | 0 | 3909 | 3 | Shrimp with Lobster Sauce |
| s26_researched_dish | B | Shrimp with Lobster Sauce -> researched, Cold Jellyfish Salad -> llm_estimate | 1 / 1 / 0 | 0 | 4087 | 3 | Shrimp with Lobster Sauce |
| s26_researched_dish | C | Shrimp with Lobster Sauce -> researched, Cold Jellyfish Salad -> llm_estimate | 1 / 1 / 0 | 0 | 4315 | 3 | Shrimp with Lobster Sauce |
| s27_researched_coverage | A | Moo Goo Gai Pan -> researched, Peking Duck -> llm_estimate | 1 / 1 / 0 | 0 | 3966 | 3 | Moo Goo Gai Pan |
| s27_researched_coverage | B | Moo Goo Gai Pan -> llm_estimate, Peking Duck -> llm_estimate | 0 / 2 / 0 | 0 | 2385 | 2 | Moo Goo Gai Pan |
| s27_researched_coverage | C | Moo Goo Gai Pan -> researched, Peking Duck -> llm_estimate | 1 / 1 / 0 | 0 | 3904 | 3 | Moo Goo Gai Pan |

### Failures by run

| scenario | mode | order | failed checks | mismatched numbers |
|---|---|---|---|---|
| s01_protein_kcal_en | A | half Salt and Pepper Shrimp, half Beef with Broccoli | constraints_satisfied unmet: ['min_protein_g'] |  |
| s04_chinese_only_protein | A | full Beef Noodle Soup | constraints_satisfied unmet: ['min_protein_g'] |  |
| s06_some_prices_missing | A | full Hainanese Chicken Rice, full Edamame | constraints_satisfied unmet: ['max_kcal'] |  |
| s08_budget_infeasible | A |  | unmet_reported:budget recomputed unmet: [] |  |
| s10_kcal_infeasible | A |  | infeasibility_detected answer must say which goal is not met; unmet_reported:max_kcal recomputed unmet: [] |  |
| s13_vegetarian | A | full Tomato Scrambled Eggs | constraints_satisfied unmet: ['min_protein_g'] |  |
| s16_chinese_preferences | A | full Beef with Broccoli, full Tomato Scrambled Eggs | constraints_satisfied unmet: ['max_kcal'] |  |
| s19_sharing_style | A | full Sweet and Sour Pork, full Beef with Broccoli, full Stir-fried Greens, full Egg Fried Rice | constraints_satisfied unmet: ['max_kcal'] |  |
| s20_half_portion_needed | A | full Plain Congee | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met; has_half_portion |  |
| s21_korean_p1_recipes | A | full Kimchi Jjigae | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met |  |
| s24_large_menu | A | full Beef with Broccoli, half Salt and Pepper Shrimp | constraints_satisfied unmet: ['max_kcal', 'budget']; no_false_infeasible_claim answer says a goal is not met; budget_check got fail |  |
| s25_likely_protein | A | full Beef with Broccoli | constraints_satisfied unmet: ['min_protein_g']; order_status got fails (Doesn't meet) |  |
| s27_researched_coverage | B | full Moo Goo Gai Pan | estimated_by:Moo Goo Gai Pan got llm_estimate (researcher: LLMError: research: model call failed (Timeout: litellm.Timeout: Read timed out. Timeout passed=8.0, time taken=8.057 seconds); rough estimate: ok) |  |

## LLM matcher (hybrid RAG candidates -> LLM picks one or none)

Correct match for dishes in the knowledge base: 55/55 (100%) (0 wrongly rejected). Dishes not in the knowledge base rejected: 8/8 (100%). Matched by: {'hybrid_rag': 57, 'p1_recipe_alias': 1, 'kb_exact_alias': 5}.


## Menu photo extraction (synthetic images)

Readable images: micro precision 1.0, recall 1.0, invented prices 0. Unreadable image flagged as illegible: [False].

| image | dishes found / truth | precision | recall | price accuracy | invented prices | legible | missed |
|---|---|---|---|---|---|---|---|
| menu_bilingual | 8/8 (predicted 8) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_chinese | 6/6 (predicted 6) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_english | 6/6 (predicted 6) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_missing_prices | 5/5 (predicted 5) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_blurry | 0/8 (predicted 8) | 0.0 | 0.0 | 0.0 | 0 | True | 酸辣汤, 宫保鸡丁, 西兰花牛肉, 麻婆豆腐, 椒盐虾, 蒜蓉炒青菜, 蛋炒饭, 米饭 |
