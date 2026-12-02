# p1/ — reused from Project 1

An unchanged copy of the parts of Project 1 (asian-dish-nutrition-agent) that MenuSnap reuses:

- `tools.py`: `template_lines`, `ingredient_lines`, `get_food_nutrition`, `estimate_portion_size`,
  `normalize_food_name`, `DISH_ALIASES`, plus the 15 built-in recipes they read.
- `usda.py`: the USDA FoodData Central client.
- `data/`: `foods.json` (44 pinned ingredients, 15 dishes), `recipes.json`, `portion_rules.json`,
  `usda_snapshot.json`.
- `tests/test_tools.py`: Project 1's tool tests, run by `uv run pytest` from the repo root.

Do not edit these files. MenuSnap code lives in `menusnap/`, and anything new (more dishes,
more ingredients) lives in the top-level `data/`.
