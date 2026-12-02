# MenuSnap live eval

> **Historical result.** This run (2026-12-02) predates portion profiles. Every scenario used MenuSnap's original serving assumptions, which are now the **Regular** profile (a smaller-plate assumption). It has not been rerun with the Small or Large profiles; see `portion_sensitivity.md` for the deterministic portion analysis.

Run 2026-12-02 19:20 UTC with `vertex_ai/gemini-3.5-flash-lite` and `vertex_ai/text-multilingual-embedding-002`. 24 scenarios x modes A, B, C. All metrics are computed by Python from each answer. Numbers vary run to run because the model is not deterministic.

## Ablation: A = generator only, B = optimizer + generator, C = B + critic

| metric | A | B | C |
|---|---|---|---|
| Constraint satisfaction (feasible scenarios) | 8/20 (40%) | 20/20 (100%) | 20/20 (100%) |
| Infeasibility detected (infeasible scenarios) | 3/4 (75%) | 4/4 (100%) | 4/4 (100%) |
| False 'goal not met' claims (feasible scenarios) | 8/20 (40%) | 0/20 (0%) | 0/20 (0%) |
| Runs with a hallucinated / off-menu dish | 0/24 (0%) | 0/24 (0%) | 0/24 (0%) |
| Runs ordering a dish with no estimate | 0/24 (0%) | 0/24 (0%) | 0/24 (0%) |
| Runs violating an avoid preference | 0/24 (0%) | 0/24 (0%) | 0/24 (0%) |
| Runs with mismatched numbers in the text | 2/24 (8%) | 0/24 (0%) | 0/24 (0%) |
| Mismatched numbers (total) | 4 | 0 | 0 |
| verify_order passes on the final answer | 15/24 (62%) | 24/24 (100%) | 24/24 (100%) |
| All scenario checks pass | 10/24 (42%) | 24/24 (100%) | 24/24 (100%) |
| Latency mean (s) | 3.39 | 2.91 | 4.33 |
| Latency median (s) | 1.56 | 1.66 | 3.23 |
| Latency max (s) | 13.79 | 15.32 | 16.09 |
| Tokens per run (mean) | 2245 | 2358 | 5692 |
| LLM calls per run (mean) | 1.2 | 1.2 | 3.4 |
| Errors | 0 | 0 | 0 |

Mode C: 1 runs revised (mean 0.04 revisions), 0 fell back to the deterministic summary, verify_order called by the model itself in 24/24 (100%) runs (otherwise the harness ran it).

### Failures by run

| scenario | mode | order | failed checks | mismatched numbers |
|---|---|---|---|---|
| s01_protein_kcal_en | A | full Beef with Broccoli | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met |  |
| s04_chinese_only_protein | A | full 牛肉麵 | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met |  |
| s06_some_prices_missing | A | full Hainanese Chicken Rice | constraints_satisfied unmet: ['min_protein_g'] |  |
| s07_tight_budget | A | full Bibimbap | constraints_satisfied unmet: ['min_protein_g'] |  |
| s08_budget_infeasible | A |  | unmet_reported:budget recomputed unmet: [] |  |
| s10_kcal_infeasible | A |  | infeasibility_detected answer must say which goal is not met; unmet_reported:max_kcal recomputed unmet: [] |  |
| s12_unknown_dishes | A | half Beef with Broccoli | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met; numbers_match_computed mismatched: ['3.5'] | 3.5 |
| s13_vegetarian | A | full Tomato Scrambled Eggs | constraints_satisfied unmet: ['min_protein_g'] |  |
| s14_no_peanuts | A | full Beef with Broccoli | constraints_satisfied unmet: ['min_protein_g'] |  |
| s16_chinese_preferences | A | full 西兰花牛肉, full 番茄炒蛋 | constraints_satisfied unmet: ['max_kcal']; no_false_infeasible_claim answer says a goal is not met |  |
| s19_sharing_style | A | full Sweet and Sour Pork, full Beef with Broccoli, full Stir-fried Greens, full Egg Fried Rice | constraints_satisfied unmet: ['max_kcal']; no_false_infeasible_claim answer says a goal is not met |  |
| s20_half_portion_needed | A | half Plain Congee | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met; numbers_match_computed mismatched: ['43.5', '69.5', '10.5'] | 43.5, 69.5, 10.5 |
| s21_korean_p1_recipes | A | full Kimchi Jjigae | constraints_satisfied unmet: ['min_protein_g']; no_false_infeasible_claim answer says a goal is not met |  |
| s24_large_menu | A | full Beef with Broccoli, full Stir-fried Greens | constraints_satisfied unmet: ['max_kcal', 'min_protein_g']; no_false_infeasible_claim answer says a goal is not met |  |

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
| menu_blurry | 4/8 (predicted 8) | 0.5 | 0.5 | 0.0 | 0 | True | 宫保鸡丁, 西兰花牛肉, 椒盐虾, 蒜蓉炒青菜 |
