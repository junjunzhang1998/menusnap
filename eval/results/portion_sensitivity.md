# Portion-profile sensitivity (deterministic)

Built by `eval/run_portion_eval.py`: no network and no real LLM (the matcher, generator and critic are the stand-ins in `eval/fakes.py`). Regular is the original serving assumption that every historical result (`offline_results.md`, `live_results.md`) used.

## 1. Scenarios under each profile (25 scenarios, mode C)

| profile | feasible | verify_order passed | claims match the checks | runs using a half order |
|---|---|---|---|---|
| small | 21/25 | 25/25 | 25/25 | 14/25 |
| regular | 21/25 | 25/25 | 25/25 | 14/25 |
| large | 20/25 | 25/25 | 25/25 | 19/25 |

Regular reproduces the expected status in 25/25 scenarios. 1 scenarios change feasibility between profiles.

| scenario | small | regular | large |
|---|---|---|---|
| s01_protein_kcal_en | feasible: full Beef with Broccoli, full Salt and Pepper Shrimp (kcal high 870, protein low 34) | feasible: full Hot and Sour Soup, full Salt and Pepper Shrimp (kcal high 909, protein low 40) | feasible: half Hot and Sour Soup, half Salt and Pepper Shrimp (kcal high 838, protein low 38) |
| s02_kcal_only_noodles | feasible: full Dan Dan Noodles (kcal high 762, protein low 16) | feasible: full Beef Noodle Soup (kcal high 780, protein low 30) | feasible: half Beef Noodle Soup, full Smashed Cucumber Salad (kcal high 663, protein low 20) |
| s03_chinese_only_kcal | feasible: full Red-braised Pork Belly, half Steamed White Rice (kcal high 668, protein low 13) | feasible: half Hot and Sour Soup, half Red-braised Pork Belly, half Steamed White Rice (kcal high 694, protein low 15) | feasible: full Hot and Sour Soup, half Steamed White Rice (kcal high 590, protein low 15) |
| s04_chinese_only_protein | feasible: full Beef Noodle Soup, full Salt and Pepper Shrimp, half Smashed Cucumber Salad (kcal high 1039, protein low 42) | feasible: half Beef Noodle Soup, full Salt and Pepper Shrimp (kcal high 1014, protein low 46) | feasible: half Xiaolongbao, half Salt and Pepper Shrimp, half Smashed Cucumber Salad (kcal high 1073, protein low 38) |
| s05_all_prices_missing | feasible: full Pho, half Pad Thai (kcal high 694, protein low 23) | feasible: half Pho, half Pad Thai (kcal high 729, protein low 22) | feasible: half Pad Thai (kcal high 700, protein low 18) |
| s06_some_prices_missing | feasible: full Hainanese Chicken Rice, full Edamame, half Miso Soup (kcal high 828, protein low 36) | feasible: full Hainanese Chicken Rice, full Miso Soup (kcal high 884, protein low 36) | feasible: half Hainanese Chicken Rice, full Salmon Sashimi (kcal high 823, protein low 38) |
| s07_tight_budget | feasible: full Bibimbap, full Steamed Rice (kcal high 1034, protein low 19) | feasible: full Bibimbap, full Steamed Rice (kcal high 1270, protein low 24) | feasible: full Bibimbap, full Steamed Rice (kcal high 1506, protein low 29) |
| s08_budget_infeasible | infeasible: half Wonton Soup (kcal high 125, protein low 3) | infeasible: half Wonton Soup (kcal high 209, protein low 5) | infeasible: full Wonton Soup (kcal high 625, protein low 17) |
| s09_protein_infeasible_veg | infeasible: full Stir-fried Greens, full Smashed Cucumber Salad, full Steamed Rice (kcal high 713, protein low 7) | infeasible: full Stir-fried Greens, full Plain Congee, full Steamed Rice (kcal high 768, protein low 8) | infeasible: full Stir-fried Greens, full Plain Congee, full Steamed Rice (kcal high 989, protein low 11) |
| s10_kcal_infeasible | infeasible: half Red-braised Pork Belly (kcal high 253, protein low 5) | infeasible: half Red-braised Pork Belly (kcal high 389, protein low 8) | infeasible: half Korean Fried Chicken (kcal high 849, protein low 25) |
| s11_conflicting_goals | infeasible: half Kung Pao Chicken (kcal high 324, protein low 8) | infeasible: full Hot and Sour Soup (kcal high 285, protein low 9) | infeasible: half Hot and Sour Soup (kcal high 214, protein low 6) |
| s12_unknown_dishes | feasible: full Beef with Broccoli, full Wonton Soup (kcal high 714, protein low 20) | feasible: full Beef with Broccoli, half Wonton Soup (kcal high 922, protein low 27) | feasible: half Beef with Broccoli (kcal high 714, protein low 21) |
| s13_vegetarian | feasible: full Tomato Scrambled Eggs, full Stir-fried Greens, full Edamame (kcal high 790, protein low 19) | feasible: full Tomato Scrambled Eggs, full Edamame (kcal high 791, protein low 21) | feasible: half Tomato Scrambled Eggs, full Edamame (kcal high 791, protein low 21) |
| s14_no_peanuts | feasible: full Beef with Broccoli, full Steamed Rice (kcal high 789, protein low 17) | feasible: full Beef with Broccoli, half Steamed Rice (kcal high 877, protein low 23) | feasible: half Beef with Broccoli, half Steamed Rice (kcal high 877, protein low 23) |
| s15_no_pork_no_spicy | feasible: full Teriyaki Chicken Rice Bowl, full Stir-fried Greens (kcal high 865, protein low 25) | feasible: full Teriyaki Chicken Rice Bowl (kcal high 870, protein low 31) | feasible: half Teriyaki Chicken Rice Bowl, half Stir-fried Greens (kcal high 772, protein low 21) |
| s16_chinese_preferences | feasible: full Beef with Broccoli, full Tomato Scrambled Eggs (kcal high 860, protein low 21) | feasible: full Beef with Broccoli, half Tomato Scrambled Eggs (kcal high 1019, protein low 27) | feasible: half Beef with Broccoli (kcal high 714, protein low 21) |
| s17_light_style | feasible: full Miso Soup, full Salmon Sashimi, full Edamame (kcal high 561, protein low 31) | feasible: full Miso Soup, full Salmon Sashimi, full Edamame (kcal high 561, protein low 31) | feasible: full Miso Soup, full Salmon Sashimi, full Edamame (kcal high 561, protein low 31) |
| s18_solo_style | feasible: full Beef Noodle Soup, half Xiaolongbao (kcal high 906, protein low 28) | feasible: full Beef Noodle Soup, half Smashed Cucumber Salad (kcal high 867, protein low 31) | feasible: half Beef Noodle Soup, full Hot and Sour Soup (kcal high 915, protein low 32) |
| s19_sharing_style | feasible: full Sweet and Sour Pork, full Stir-fried Greens, full Egg Fried Rice, full Spring Rolls (kcal high 2362, protein low 30) | feasible: full Sweet and Sour Pork, half Stir-fried Greens, full Egg Fried Rice, half Hot and Sour Soup (kcal high 2388, protein low 38) | feasible: half Stir-fried Greens, full Egg Fried Rice, full Hot and Sour Soup, half Spring Rolls (kcal high 2393, protein low 38) |
| s20_half_portion_needed | feasible: half General Tso's Chicken, full Plain Congee (kcal high 449, protein low 8) | feasible: half General Tso's Chicken, half Plain Congee (kcal high 631, protein low 12) | infeasible: full Plain Congee (kcal high 208, protein low 2) |
| s21_korean_p1_recipes | feasible: half Korean Fried Chicken (kcal high 849, protein low 25) | feasible: half Korean Fried Chicken (kcal high 849, protein low 25) | feasible: half Korean Fried Chicken (kcal high 849, protein low 25) |
| s22_vietnamese_thai_accents | feasible: full Beef Pho, half Pad Thai (kcal high 694, protein low 23) | feasible: half Beef Pho, half Pad Thai (kcal high 729, protein low 22) | feasible: half Pad Thai (kcal high 700, protein low 18) |
| s23_no_goals | feasible: half Shredded Pork with Green Pepper (kcal high 232, protein low 6) | feasible: full Shredded Pork with Green Pepper (kcal high 713, protein low 18) | feasible: full Shredded Pork with Green Pepper (kcal high 1426, protein low 37) |
| s24_large_menu | feasible: full Salt and Pepper Shrimp, full Hot and Sour Soup, half Beef Chow Fun (kcal high 895, protein low 33) | feasible: full Salt and Pepper Shrimp, full Hot and Sour Soup (kcal high 909, protein low 40) | feasible: half Salt and Pepper Shrimp, half Wonton Soup (kcal high 937, protein low 40) |
| s25_likely_protein | feasible: half Kung Pao Chicken, full Salt & Pepper Shrimp (kcal high 730, protein low 28) | feasible: full Salt & Pepper Shrimp, half Steamed Rice (kcal high 787, protein low 33) | feasible: half Salt & Pepper Shrimp, half Steamed Rice (kcal high 787, protein low 33) |

## 2. USDA restaurant orders vs MenuSnap (calibration, not validation)

The USDA order weights below also set the Large profile's midpoint for plated entrées and noodle plates, so agreement on weight is expected by construction. kcal/protein per 100 g do not depend on the profile (the recipe never changes); for kung pao and General Tso's they are the same numbers as the FNDDS check in `offline_results.md`. Only directly or partially matched records with a full-order weight are listed.

| dish | match | USDA order g | kcal/100 g error | protein/100 g error | profile | MenuSnap order g | weight error | MenuSnap kcal (low/typ/high) | USDA kcal | typical kcal error | USDA kcal in range | MenuSnap protein (low/typ/high) | USDA protein | USDA protein in range | protein low above USDA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kung pao chicken | direct | 604 | +70% | +33% | small | 130–260 | -68% | 247/428/647 | 779 | -45% | NO | 17/25/34 | 59 | NO | no |
| kung pao chicken | direct | 604 | +70% | +33% | regular | 200–400 | -50% | 380/659/996 | 779 | -15% | yes | 26/39/52 | 59 | NO | no |
| kung pao chicken | direct | 604 | +70% | +33% | large | 400–800 | -1% | 760/1317/1992 | 779 | +69% | yes | 52/78/104 | 59 | yes | no |
| general tso's chicken | direct | 535 | -17% | -8% | small | 130–260 | -64% | 269/476/730 | 1578 | -70% | NO | 15/23/31 | 69 | NO | no |
| general tso's chicken | direct | 535 | -17% | -8% | regular | 200–400 | -44% | 414/732/1123 | 1578 | -54% | NO | 24/36/47 | 69 | NO | no |
| general tso's chicken | direct | 535 | -17% | -8% | large | 400–800 | +12% | 828/1463/2245 | 1578 | -7% | yes | 47/71/95 | 69 | yes | no |
| sweet and sour pork | direct | 609 | -4% | +14% | small | 130–260 | -68% | 289/505/769 | 1644 | -69% | NO | 13/20/26 | 54.3 | NO | no |
| sweet and sour pork | direct | 609 | -4% | +14% | regular | 200–400 | -51% | 444/776/1182 | 1644 | -53% | NO | 20/30/41 | 54.3 | NO | no |
| sweet and sour pork | direct | 609 | -4% | +14% | large | 400–800 | -1% | 888/1553/2365 | 1644 | -6% | yes | 41/61/81 | 54.3 | yes | no |
| chicken chow mein | direct | 604 | +101% | +16% | small | 210–350 | -54% | 313/479/676 | 513 | -7% | yes | 16/22/27 | 40.8 | NO | no |
| chicken chow mein | direct | 604 | +101% | +16% | regular | 300–500 | -34% | 447/684/966 | 513 | +33% | yes | 23/31/39 | 40.8 | NO | no |
| chicken chow mein | direct | 604 | +101% | +16% | large | 450–750 | -1% | 670/1026/1449 | 513 | +100% | NO | 35/47/59 | 40.8 | yes | no |
| chicken chow mein | partial | 741 | +41% | +64% | small | 210–350 | -62% | 313/479/676 | 897 | -47% | NO | 16/22/27 | 35.3 | NO | no |
| chicken chow mein | partial | 741 | +41% | +64% | regular | 300–500 | -46% | 447/684/966 | 897 | -24% | yes | 23/31/39 | 35.3 | yes | no |
| chicken chow mein | partial | 741 | +41% | +64% | large | 450–750 | -19% | 670/1026/1449 | 897 | +14% | yes | 35/47/59 | 35.3 | yes | no |
| beef with broccoli | partial | 574 | +45% | +51% | small | 130–260 | -66% | 163/296/464 | 603 | -51% | NO | 14/21/28 | 40.6 | NO | no |
| beef with broccoli | partial | 574 | +45% | +51% | regular | 200–400 | -48% | 251/456/714 | 603 | -24% | yes | 21/32/43 | 40.6 | yes | no |
| beef with broccoli | partial | 574 | +45% | +51% | large | 400–800 | +5% | 501/911/1427 | 603 | +51% | yes | 43/64/85 | 40.6 | NO | YES |

How to read this:
- Larger orders fix the under-estimate for dishes whose recipe density is close to USDA's (General Tso's, sweet and sour pork) but make dishes whose recipe is much denser than USDA's (kung pao, chicken chow mein) over-estimate more.
- Over-estimating kcal makes the calorie-cap check stricter, but it is not universally safe: when MenuSnap's protein density is higher than USDA's, its low protein estimate can be above the real amount, and the protein-goal check becomes optimistic (column *protein low above USDA*).
- These are averages of US Chinese restaurant orders from USDA SR Legacy; a given restaurant can differ a lot.
- Recipe composition was not recalibrated; the density errors above remain a limitation.
