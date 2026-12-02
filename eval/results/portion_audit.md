# Portion audit (current assumptions)

Read-only audit of how each knowledge-base dish gets its serving weight. Built by `scripts/audit_portions.py` from the current code and data. `modeled typical` is the midpoint MenuSnap actually uses (Project 1's `template_lines` scales the typical estimate by the midpoint of low and high, not by the portion rule's `grams_typical`, shown separately).

| # | dish | course | low g | modeled typical g | P1 rule typical g | high g | source of serving weight | USDA restaurant evidence | kcal low/typ/high |
|---|---|---|---|---|---|---|---|---|---|
| 1 | tomato scrambled eggs | main | 200 | 300 | 300 | 400 | Project 1 portion rule 'stir-fry dish' x 1 plate (assumption - needs verification) | none | 216/390/609 |
| 2 | dumplings | dim sum | 200 | 280 | 270 | 360 | Project 1 portion rule 'dumpling' x 1 plate (assumption - needs verification) | none | 425/657/925 |
| 3 | steamed pork buns | dim sum | 240 | 315 | 300 | 390 | Project 1 portion rule 'bao' x 3 piece (assumption - needs verification) | none | 593/820/1068 |
| 4 | xiaolongbao | dim sum | 130 | 215 | 200 | 300 | Project 1 portion rule 'xiaolongbao' x 1 plate (assumption - needs verification) | none | 289/498/721 |
| 5 | mapo tofu | main | 200 | 300 | 300 | 400 | Project 1 portion rule 'stir-fry dish' x 1 plate (assumption - needs verification) | none | 313/557/861 |
| 6 | egg fried rice | rice | 300 | 400 | 400 | 500 | Project 1 portion rule 'fried rice' x 1 plate (assumption - needs verification) | partial: USDA 167668 no order weight | 447/662/911 |
| 7 | stir-fried greens | vegetable | 150 | 225 | 220 | 300 | Project 1 portion rule 'vegetable dish' x 1 plate (assumption - needs verification) | none | 79/173/303 |
| 8 | red-braised pork belly | main | 100 | 130 | 130 | 160 | Project 1 portion rule 'braised meat' x 1 plate (assumption - needs verification) | none | 453/610/777 |
| 9 | plain congee | rice | 250 | 325 | 300 | 400 | Project 1 portion rule 'congee' x 1 bowl (assumption - needs verification) | none | 87/113/139 |
| 10 | shredded pork with green pepper | main | 200 | 300 | 300 | 400 | Project 1 portion rule 'stir-fry dish' x 1 plate (assumption - needs verification) | none | 250/455/713 |
| 11 | ramen | noodles | 600 | 750 | 750 | 900 | Project 1 portion rule 'noodle soup' x 1 bowl (assumption - needs verification) | none | 583/773/982 |
| 12 | bibimbap | rice | 400 | 500 | 500 | 600 | Project 1 portion rule 'rice bowl' x 1 bowl (assumption - needs verification) | none | 545/734/944 |
| 13 | kimchi jjigae | soup | 300 | 400 | 400 | 500 | Project 1 portion rule 'stew' x 1 bowl (assumption - needs verification) | none | 274/397/534 |
| 14 | korean fried chicken | main | 250 | 350 | 350 | 450 | Project 1 portion rule 'fried chicken piece' x 1 plate (assumption - needs verification) | none | 785/1210/1698 |
| 15 | tteokbokki | main | 200 | 300 | 300 | 400 | Project 1 portion rule 'stir-fry dish' x 1 plate (assumption - needs verification) | none | 324/513/719 |
| 16 | beef noodle soup | noodles | 600 | 750 | 750 | 900 | Project 1 portion rule 'noodle soup' x 1 bowl (assumption - needs verification) | none | 456/610/779 |
| 17 | scallion pancake | appetizer | 120 | 160 |  | 200 | MenuSnap explicit range (my assumption) | none | 293/451/641 |
| 18 | kung pao chicken | main | 200 | 300 | 300 | 400 | Project 1 portion rule 'stir-fry dish' x 1 plate (assumption - needs verification) | direct: USDA 167676 order 604 g | 380/659/996 |
| 19 | dan dan noodles | noodles | 300 | 375 |  | 450 | MenuSnap explicit range (my assumption) | none | 621/842/1088 |
| 20 | pho | noodles | 600 | 750 | 750 | 900 | Project 1 portion rule 'noodle soup' x 1 bowl (assumption - needs verification) | none | 310/413/525 |
| 21 | hot and sour soup | soup | 250 | 350 | 350 | 450 | Project 1 portion rule 'soup' x 1 bowl (assumption - needs verification) | none | 127/199/285 |
| 22 | wonton soup | soup | 250 | 350 | 350 | 450 | Project 1 portion rule 'soup' x 1 bowl (assumption - needs verification) | none | 209/308/416 |
| 23 | char siu bbq pork | main | 150 | 200 |  | 250 | MenuSnap explicit range (my assumption) | none | 344/494/662 |
| 24 | general tso's chicken | main | 200 | 300 | 300 | 400 | Project 1 portion rule 'stir-fry dish' x 1 plate (assumption - needs verification) | direct: USDA 167675 order 535 g | 414/732/1123 |
| 25 | sweet and sour pork | main | 200 | 300 | 300 | 400 | Project 1 portion rule 'stir-fry dish' x 1 plate (assumption - needs verification) | direct: USDA 168082 order 609 g | 444/776/1182 |
| 26 | beef with broccoli | main | 200 | 300 | 300 | 400 | Project 1 portion rule 'stir-fry dish' x 1 plate (assumption - needs verification) | partial: USDA 168072 order 574 g | 251/456/714 |
| 27 | chicken chow mein | noodles | 300 | 400 |  | 500 | MenuSnap explicit range (my assumption) | direct: USDA 168083 order 604 g; partial: USDA 167677 order 741 g | 447/684/966 |
| 28 | spring rolls | appetizer | 120 | 195 | 195 | 270 | Project 1 portion rule 'fried roll' x 3 piece (assumption - needs verification) | partial: USDA 167667 no order weight | 232/457/743 |
| 29 | salt and pepper shrimp | main | 200 | 250 |  | 300 | MenuSnap explicit range (my assumption) | none | 289/440/624 |
| 30 | fish-fragrant eggplant | main | 200 | 300 | 300 | 400 | Project 1 portion rule 'stir-fry dish' x 1 plate (assumption - needs verification) | none | 261/502/817 |
| 31 | dry-fried green beans | vegetable | 150 | 225 | 220 | 300 | Project 1 portion rule 'vegetable dish' x 1 plate (assumption - needs verification) | none | 148/313/537 |
| 32 | hainanese chicken rice | rice | 400 | 475 |  | 550 | MenuSnap explicit range (my assumption) | none | 505/652/816 |
| 33 | beef chow fun | noodles | 350 | 425 |  | 500 | MenuSnap explicit range (my assumption) | none | 488/682/908 |
| 34 | pad thai | noodles | 350 | 425 |  | 500 | MenuSnap explicit range (my assumption) | none | 520/712/932 |
| 35 | teriyaki chicken rice bowl | rice | 400 | 500 | 500 | 600 | Project 1 portion rule 'rice bowl' x 1 bowl (assumption - needs verification) | none | 509/681/870 |
| 36 | miso soup | soup | 200 | 250 |  | 300 | MenuSnap explicit range (my assumption) | none | 45/56/67 |
| 37 | edamame | appetizer | 80 | 115 |  | 150 | MenuSnap explicit range (my assumption) | none | 97/139/182 |
| 38 | salmon sashimi | appetizer | 90 | 120 |  | 150 | MenuSnap explicit range (my assumption) | none | 187/250/312 |
| 39 | beef bulgogi | main | 200 | 260 |  | 320 | MenuSnap explicit range (my assumption) | none | 256/377/519 |
| 40 | steamed white rice | rice | 150 | 200 | 200 | 250 | Project 1 portion rule 'plain rice' x 1 bowl (assumption - needs verification) | none | 195/260/325 |
| 41 | smashed cucumber salad | vegetable | 150 | 200 |  | 250 | MenuSnap explicit range (my assumption) | none | 59/109/175 |

28 dishes use a Project 1 portion rule, 13 use an explicit MenuSnap range. Every serving weight is an assumption; 7 of 41 dishes have any USDA restaurant record (direct or partial), and none of these weights was set from that evidence.

## Current estimates vs USDA SR Legacy restaurant records (direct and partial matches)

Calibration reference, not independent validation. kcal/protein per 100 g for several records equal the FNDDS values already used in `offline_results.md` (column *same as FNDDS*), so the density comparison is not new evidence; the order weights are.

| dish | match | USDA record | current g (low–high) | USDA order g (samples) | order / current midpoint | kcal/100 g ours vs USDA | protein/100 g ours vs USDA | same as FNDDS | current kcal range | USDA kcal per order | ours at USDA weight (low–high) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kung_pao_chicken | direct | Restaurant, Chinese, kung pao chicken (167676) | 200–400 | 604 (37) | 2.01 | 220 vs 129 (+70%) | 12.9 vs 9.76 (+33%) | yes | 380–996 | 779 | 1148–1504 |
| general_tsos_chicken | direct | Restaurant, Chinese, general tso's chicken (167675) | 200–400 | 535 (38) | 1.78 | 244 vs 295 (-17%) | 11.9 vs 12.9 (-8%) | yes | 414–1123 | 1578 | 1108–1502 |
| sweet_and_sour_pork | direct | Restaurant, Chinese, sweet and sour pork (168082) | 200–400 | 609 (36) | 2.03 | 259 vs 270 (-4%) | 10.2 vs 8.91 (+14%) | no | 444–1182 | 1644 | 1352–1800 |
| chow_mein | direct | Restaurant, Chinese, chicken chow mein (168083) | 300–500 | 604 (37) | 1.51 | 171 vs 85 (+101%) | 7.8 vs 6.76 (+16%) | no | 447–966 | 513 | 900–1167 |
| beef_and_broccoli | partial | Restaurant, Chinese, beef and vegetables (168072) | 200–400 | 574 (36) | 1.91 | 152 vs 105 (+45%) | 10.7 vs 7.08 (+51%) | no | 251–714 | 603 | 720–1024 |
| spring_rolls | partial | Restaurant, Chinese, egg rolls, assorted (167667) | 120–270 | none | – | 234 vs 250 (-6%) | 5.4 vs 8.28 (-35%) | no | 232–743 | – | – |
| egg_fried_rice | partial | Restaurant, Chinese, fried rice, without meat (167668) | 300–500 | none | – | 166 vs 174 (-5%) | 4.2 vs 4.05 (+4%) | yes | 447–911 | – | – |
| chow_mein | partial | Restaurant, Chinese, vegetable lo mein, without meat (167677) | 300–500 | 741 (12) | 1.85 | 171 vs 121 (+41%) | 7.8 vs 4.77 (+64%) | no | 447–966 | 897 | 1104–1431 |
