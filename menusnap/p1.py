"""Import Project 1's tools from p1/ (an unchanged copy).

p1/tools.py does `from usda import ...` as a top-level import, so p1/ goes on sys.path before
it is imported. Everything MenuSnap reuses from Project 1 comes through this module.
"""

import sys
from pathlib import Path

P1_DIR = Path(__file__).resolve().parent.parent / "p1"
if str(P1_DIR) not in sys.path:
    sys.path.insert(0, str(P1_DIR))

import tools  # noqa: E402  (Project 1's tools.py)

DISH_ALIASES = tools.DISH_ALIASES
P1_DISHES = tools.DISHES
P1_RECIPES = tools.RECIPES
PINNED_FOODS = tools.FOODS
SNAPSHOT = tools.SNAPSHOT
estimate_portion_size = tools.estimate_portion_size
get_food_nutrition = tools.get_food_nutrition
ingredient_lines = tools.ingredient_lines
is_water = tools.is_water
normalize_food_name = tools.normalize_food_name
template_lines = tools.template_lines
