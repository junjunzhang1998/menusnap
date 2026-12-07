# MenuSnap live eval

Run 2026-12-07 05:22 UTC with `vertex_ai/gemini-3.5-flash-lite` and `vertex_ai/text-multilingual-embedding-002`. 25 scenarios x modes A, B, C. All metrics are computed by Python from each answer. Numbers vary run to run because the model is not deterministic. Portion profile: as set in eval/scenarios.json (Regular for every scenario). Goal rule: calorie cap strict (high estimate), protein typical ("likely" counts as meeting it); see menusnap/optimize.py GOAL_STRICTNESS.

## Ablation: A = generator only, B = optimizer + generator, C = B + critic

| metric | A | B | C |
|---|---|---|---|
| Constraint satisfaction (feasible scenarios) | 12/21 (57%) | 21/21 (100%) | 21/21 (100%) |
| Infeasibility detected (infeasible scenarios) | 3/4 (75%) | 4/4 (100%) | 4/4 (100%) |
| False 'goal not met' claims (feasible scenarios) | 3/21 (14%) | 0/21 (0%) | 0/21 (0%) |
| Runs with a hallucinated / off-menu dish | 0/25 (0%) | 0/25 (0%) | 0/25 (0%) |
| Runs ordering a dish with no estimate | 0/25 (0%) | 0/25 (0%) | 0/25 (0%) |
| Runs violating an avoid preference | 0/25 (0%) | 0/25 (0%) | 0/25 (0%) |
| Runs with mismatched numbers in the text | 0/25 (0%) | 0/25 (0%) | 0/25 (0%) |
| Mismatched numbers (total) | 0 | 0 | 0 |
| verify_order passes on the final answer | 13/25 (52%) | 25/25 (100%) | 25/25 (100%) |
| Status 'Meets your goals' (feasible scenarios) | 8/21 (38%) | 20/21 (95%) | 20/21 (95%) |
| Status 'Likely meets' (feasible scenarios) | 4/21 (19%) | 1/21 (5%) | 1/21 (5%) |
| Claimed overall status matches Python | 15/25 (60%) | 25/25 (100%) | 25/25 (100%) |
| All scenario checks pass | 14/25 (56%) | 25/25 (100%) | 25/25 (100%) |
| Latency mean (s) | 2.37 | 2.02 | 3.51 |
| Latency median (s) | 1.39 | 1.39 | 2.91 |
| Latency max (s) | 11.13 | 11.34 | 12.79 |
| Tokens per run (mean) | 2720 | 3550 | 8668 |
| LLM calls per run (mean) | 1.2 | 1.2 | 3.2 |
| Errors | 0 | 0 | 0 |

Mode C: 0 runs revised (mean 0 revisions), 0 fell back to the deterministic summary, verify_order called by the model itself in 25/25 (100%) runs (otherwise the harness ran it).

### Failures by run

| scenario | mode | order | failed checks | mismatched numbers |
|---|---|---|---|---|
| s01_protein_kcal_en | A | full Beef with Broccoli | constraints_satisfied unmet: ['min_protein_g'] |  |
| s04_chinese_only_protein | A | full Salt and Pepper Shrimp | constraints_satisfied unmet: ['min_protein_g'] |  |
| s08_budget_infeasible | A |  | unmet_reported:budget recomputed unmet: [] |  |
| s10_kcal_infeasible | A |  | infeasibility_detected answer must say which goal is not met; unmet_reported:max_kcal recomputed unmet: [] |  |
| s12_unknown_dishes | A | half Beef with Broccoli | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met |  |
| s15_no_pork_no_spicy | A | full Teriyaki Chicken Rice Bowl, full Stir-fried Greens | constraints_satisfied unmet: ['max_kcal'] |  |
| s19_sharing_style | A | full Sweet and Sour Pork, full Beef with Broccoli, full Egg Fried Rice, full Hot and Sour Soup | constraints_satisfied unmet: ['max_kcal'] |  |
| s20_half_portion_needed | A | full Plain Congee | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met; has_half_portion |  |
| s21_korean_p1_recipes | A | full Kimchi Jjigae | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met |  |
| s24_large_menu | A | full Salt and Pepper Shrimp | constraints_satisfied unmet: ['min_protein_g'] |  |
| s25_likely_protein | A | full Beef with Broccoli | constraints_satisfied unmet: ['min_protein_g']; order_status got fails (Doesn't meet) |  |

## LLM matcher (hybrid RAG candidates -> LLM picks one or none)

Correct match for dishes in the knowledge base: 55/55 (100%) (0 wrongly rejected). Dishes not in the knowledge base rejected: 8/8 (100%). Matched by: {'hybrid_rag': 57, 'p1_recipe_alias': 1, 'kb_exact_alias': 5}.


## Menu photo extraction (synthetic images)

Readable images: micro precision 1.0, recall 1.0, invented prices 0. Unreadable image flagged as illegible: [True].

| image | dishes found / truth | precision | recall | price accuracy | invented prices | legible | missed |
|---|---|---|---|---|---|---|---|
| menu_bilingual | 8/8 (predicted 8) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_chinese | 6/6 (predicted 6) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_english | 6/6 (predicted 6) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_missing_prices | 5/5 (predicted 5) | 1.0 | 1.0 | 1.0 | 0 | True |  |
| menu_blurry | 0/8 (predicted 0) | 0.0 | 0.0 | 0.0 | 0 | False | 酸辣汤, 宫保鸡丁, 西兰花牛肉, 麻婆豆腐, 椒盐虾, 蒜蓉炒青菜, 蛋炒饭, 米饭 |
