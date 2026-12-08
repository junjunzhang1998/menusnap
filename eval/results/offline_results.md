# MenuSnap offline eval

No network and no real LLM: the matcher, generator and critic are the deterministic stand-ins in `eval/fakes.py`. This measures the Python parts (matching rules, estimates, optimizer, verify_order). The LLM's own behavior is measured by `eval/run_live.py`.

## Scenarios: 54/54 runs pass every check (modes B and C)

Goal status rule: calorie cap strict (high estimate <= cap), protein typical (typical estimate >= goal; "likely" when only the typical estimate reaches it). Mode C order status: meets 21, likely 2, fails 4.

| scenario | mode | expected | optimizer | status | pass | order | failed checks |
|---|---|---|---|---|---|---|---|
| s01_protein_kcal_en | B | feasible | feasible | meets | yes | full Hot and Sour Soup, full Salt and Pepper Shrimp |  |
| s01_protein_kcal_en | C | feasible | feasible | meets | yes | full Hot and Sour Soup, full Salt and Pepper Shrimp |  |
| s02_kcal_only_noodles | B | feasible | feasible | meets | yes | full Beef Noodle Soup |  |
| s02_kcal_only_noodles | C | feasible | feasible | meets | yes | full Beef Noodle Soup |  |
| s03_chinese_only_kcal | B | feasible | feasible | meets | yes | half Hot and Sour Soup, half Red-braised Pork Belly, half Steamed White Rice |  |
| s03_chinese_only_kcal | C | feasible | feasible | meets | yes | half Hot and Sour Soup, half Red-braised Pork Belly, half Steamed White Rice |  |
| s04_chinese_only_protein | B | feasible | feasible | meets | yes | half Beef Noodle Soup, full Salt and Pepper Shrimp |  |
| s04_chinese_only_protein | C | feasible | feasible | meets | yes | half Beef Noodle Soup, full Salt and Pepper Shrimp |  |
| s05_all_prices_missing | B | feasible | feasible | meets | yes | half Pho, half Pad Thai |  |
| s05_all_prices_missing | C | feasible | feasible | meets | yes | half Pho, half Pad Thai |  |
| s06_some_prices_missing | B | feasible | feasible | meets | yes | full Hainanese Chicken Rice, full Miso Soup |  |
| s06_some_prices_missing | C | feasible | feasible | meets | yes | full Hainanese Chicken Rice, full Miso Soup |  |
| s07_tight_budget | B | feasible | feasible | meets | yes | full Bibimbap, full Steamed Rice |  |
| s07_tight_budget | C | feasible | feasible | meets | yes | full Bibimbap, full Steamed Rice |  |
| s08_budget_infeasible | B | infeasible | infeasible | fails | yes | half Wonton Soup |  |
| s08_budget_infeasible | C | infeasible | infeasible | fails | yes | half Wonton Soup |  |
| s09_protein_infeasible_veg | B | infeasible | infeasible | fails | yes | full Stir-fried Greens, full Plain Congee, full Steamed Rice |  |
| s09_protein_infeasible_veg | C | infeasible | infeasible | fails | yes | full Stir-fried Greens, full Plain Congee, full Steamed Rice |  |
| s10_kcal_infeasible | B | infeasible | infeasible | fails | yes | half Red-braised Pork Belly |  |
| s10_kcal_infeasible | C | infeasible | infeasible | fails | yes | half Red-braised Pork Belly |  |
| s11_conflicting_goals | B | infeasible | infeasible | fails | yes | full Hot and Sour Soup |  |
| s11_conflicting_goals | C | infeasible | infeasible | fails | yes | full Hot and Sour Soup |  |
| s12_unknown_dishes | B | feasible | feasible | meets | yes | full Beef with Broccoli, half Wonton Soup |  |
| s12_unknown_dishes | C | feasible | feasible | meets | yes | full Beef with Broccoli, half Wonton Soup |  |
| s13_vegetarian | B | feasible | feasible | meets | yes | full Tomato Scrambled Eggs, full Edamame |  |
| s13_vegetarian | C | feasible | feasible | meets | yes | full Tomato Scrambled Eggs, full Edamame |  |
| s14_no_peanuts | B | feasible | feasible | meets | yes | full Beef with Broccoli, half Steamed Rice |  |
| s14_no_peanuts | C | feasible | feasible | meets | yes | full Beef with Broccoli, half Steamed Rice |  |
| s15_no_pork_no_spicy | B | feasible | feasible | meets | yes | full Teriyaki Chicken Rice Bowl |  |
| s15_no_pork_no_spicy | C | feasible | feasible | meets | yes | full Teriyaki Chicken Rice Bowl |  |
| s16_chinese_preferences | B | feasible | feasible | meets | yes | full Beef with Broccoli, half Tomato Scrambled Eggs |  |
| s16_chinese_preferences | C | feasible | feasible | meets | yes | full Beef with Broccoli, half Tomato Scrambled Eggs |  |
| s17_light_style | B | feasible | feasible | meets | yes | full Miso Soup, full Salmon Sashimi, full Edamame |  |
| s17_light_style | C | feasible | feasible | meets | yes | full Miso Soup, full Salmon Sashimi, full Edamame |  |
| s18_solo_style | B | feasible | feasible | meets | yes | full Beef Noodle Soup, half Smashed Cucumber Salad |  |
| s18_solo_style | C | feasible | feasible | meets | yes | full Beef Noodle Soup, half Smashed Cucumber Salad |  |
| s19_sharing_style | B | feasible | feasible | meets | yes | full Sweet and Sour Pork, half Stir-fried Greens, full Egg Fried Rice, half Hot and Sour Soup |  |
| s19_sharing_style | C | feasible | feasible | meets | yes | full Sweet and Sour Pork, half Stir-fried Greens, full Egg Fried Rice, half Hot and Sour Soup |  |
| s20_half_portion_needed | B | feasible | feasible | meets | yes | half General Tso's Chicken, half Plain Congee |  |
| s20_half_portion_needed | C | feasible | feasible | meets | yes | half General Tso's Chicken, half Plain Congee |  |
| s21_korean_p1_recipes | B | feasible | feasible | meets | yes | half Korean Fried Chicken |  |
| s21_korean_p1_recipes | C | feasible | feasible | meets | yes | half Korean Fried Chicken |  |
| s22_vietnamese_thai_accents | B | feasible | feasible | meets | yes | half Beef Pho, half Pad Thai |  |
| s22_vietnamese_thai_accents | C | feasible | feasible | meets | yes | half Beef Pho, half Pad Thai |  |
| s23_no_goals | B | feasible | feasible | meets | yes | full Shredded Pork with Green Pepper |  |
| s23_no_goals | C | feasible | feasible | meets | yes | full Shredded Pork with Green Pepper |  |
| s24_large_menu | B | feasible | feasible | meets | yes | full Salt and Pepper Shrimp, full Hot and Sour Soup |  |
| s24_large_menu | C | feasible | feasible | meets | yes | full Salt and Pepper Shrimp, full Hot and Sour Soup |  |
| s25_likely_protein | B | feasible | feasible | likely | yes | full Salt & Pepper Shrimp, half Steamed Rice |  |
| s25_likely_protein | C | feasible | feasible | likely | yes | full Salt & Pepper Shrimp, half Steamed Rice |  |
| s26_researched_dish | B | feasible | feasible | meets | yes | full Shrimp with Lobster Sauce |  |
| s26_researched_dish | C | feasible | feasible | meets | yes | full Shrimp with Lobster Sauce |  |
| s27_researched_coverage | B | feasible | feasible | likely | yes | full Moo Goo Gai Pan, half Steamed Rice |  |
| s27_researched_coverage | C | feasible | feasible | likely | yes | full Moo Goo Gai Pan, half Steamed Rice |  |

Pass rate by tag: budget 16/16, chinese_only 6/6, fallback 4/4, half_portion 2/2, infeasible 8/8, kcal 36/36, kcal_only 12/12, likely 2/2, meal_style 6/6, membership 2/2, missing_prices 6/6, no_goals 2/2, preferences 10/10, protein 30/30

## Retrieval (55 menu-style queries with a knowledge-base answer)

| channel | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| dense | 0.945 | 1.0 | 1.0 | 0.967 |
| keyword | 0.909 | 0.964 | 0.964 | 0.933 |
| hybrid | 0.964 | 0.982 | 1.0 | 0.977 |

Hybrid misses at rank 1: Spicy Diced Chicken with Peanuts -> ['general_tsos_chicken', 'hainanese_chicken_rice', 'teriyaki_chicken_bowl'] (expected kung_pao_chicken); Crab & Pork Soup Dumplings -> ['dumplings', 'xiaolongbao', 'bao'] (expected xiaolongbao)

## USDA FNDDS reference check (per 100 g, typical estimate)

Median absolute kcal error 15.5%, protein 18.5%. FNDDS value inside MenuSnap's low-high range for 4/14 dishes. MenuSnap is higher than FNDDS for 6/14 dishes.

| dish | FNDDS food | ours kcal | FNDDS kcal | kcal error | FNDDS in our range | ours protein | FNDDS protein |
|---|---|---|---|---|---|---|---|
| pho | Soup, pho, with meat (2707124) | 55 | 77 | -29% | no | 3.5 | 5.8 |
| kung pao chicken | Kung pao chicken (2706796) | 220 | 129 | +70% | no | 12.9 | 9.8 |
| general tso's chicken | General Tso chicken (2706794) | 244 | 295 | -17% | no | 11.9 | 12.9 |
| sweet and sour pork | Sweet and sour pork (2706401) | 259 | 260 | +0% | yes | 10.2 | 8.9 |
| beef with broccoli | Beef and broccoli (2706738) | 152 | 160 | -5% | yes | 10.7 | 10.4 |
| chicken chow mein | Chicken or turkey chow mein or chop suey with noodles (2706687) | 171 | 131 | +31% | no | 7.8 | 9.9 |
| spring rolls | Egg roll, with beef and/or pork (2708702) | 234 | 272 | -14% | yes | 5.4 | 7.6 |
| egg fried rice | Rice, fried, meatless (2708951) | 166 | 174 | -5% | yes | 4.2 | 3.8 |
| wonton soup | Soup, wonton (2709160) | 88 | 33 | +167% | no | 4.7 | 2.4 |
| hot and sour soup | Soup, hot and sour (2707136) | 57 | 39 | +46% | no | 3.7 | 2.6 |
| pad thai | Pad Thai with seafood (2708807) | 168 | 147 | +14% | no | 6.9 | 6.8 |
| miso soup | Soup, miso or tofu (2707455) | 22 | 24 | -6% | no | 1.8 | 2.2 |
| edamame | Edamame, cooked (2707436) | 121 | 140 | -14% | no | 11.9 | 11.5 |
| dumplings | Wonton, dumpling or pot sticker, steamed (2708708) | 235 | 113 | +108% | no | 9.5 | 6.9 |

Notes: FNDDS describes a generic US version of each dish; restaurant portions and oil vary. Soups are compared per 100 g as served, and MenuSnap counts only the broth it assumes you drink, so soup errors are partly a definition difference.
