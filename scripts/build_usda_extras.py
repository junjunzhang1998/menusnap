"""Fetch MenuSnap's extra USDA data by pinned FDC ID and save it next to the knowledge base.

One-off helper, not used by the app at runtime. Needs USDA_API_KEY. Writes:
- data/extra_foods.json: ingredients the new knowledge-base recipes use that Project 1 did not
  pin (rice noodles, sesame paste, ...), in the same shape as p1/data/usda_snapshot.json.
- data/fndds_references.json: USDA FNDDS mixed-dish values per 100 g, used only by the offline
  eval to compare MenuSnap's per-100 g estimates against an independent reference.

Run from the repo root:  uv run python scripts/build_usda_extras.py
"""

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p1"))  # Project 1's USDA client, unchanged

from usda import USDAError, fetch_food  # noqa: E402

# name used in data/kb_dishes.json recipes -> (FDC ID, other names it may be written as)
EXTRA_FOODS = {
    "rice noodles": (168914, ["cooked rice noodles", "rice vermicelli", "米粉", "河粉", "bánh phở"]),
    "beef broth": (172923, ["broth", "beef stock", "牛肉汤"]),
    "sesame paste": (170191, ["chinese sesame paste", "芝麻酱", "tahini"]),
    "green beans": (169141, ["string beans", "snap beans", "四季豆", "豆角"]),
    "cucumber": (168409, ["cucumbers", "黄瓜"]),
    "miso": (172442, ["miso paste", "味噌"]),
    "edamame": (168411, ["soybeans in pods", "毛豆"]),
    # Added for the recipe researcher (menusnap/agents/researcher.py): common Chinese-American
    # ingredients no knowledge-base recipe uses. USDA has no tofu skin (yuba), so it stays out.
    "snow peas": (170010, ["snow pea", "sugar snap peas", "snap peas", "edible-podded peas", "荷兰豆"]),
    "water chestnuts": (170067, ["water chestnut", "sliced water chestnuts", "马蹄", "荸荠"]),
    "bamboo shoots": (169212, ["bamboo shoot", "sliced bamboo shoots", "竹笋", "笋"]),
    "hoisin sauce": (172886, ["hoisin", "海鲜酱"]),
    "duck": (172409, ["roast duck", "roasted duck", "duck meat", "duck with skin", "鸭", "烤鸭"]),
    "oyster sauce": (174529, ["蚝油"]),
    "chicken broth": (174536, ["chicken stock", "鸡汤"]),
}

# knowledge-base dish id -> FNDDS food that describes the same dish
FNDDS_REFERENCES = {
    "pho": 2707124,  # Soup, pho, with meat
    "kung_pao_chicken": 2706796,  # Kung pao chicken
    "general_tsos_chicken": 2706794,  # General Tso chicken
    "sweet_and_sour_pork": 2706401,  # Sweet and sour pork
    "beef_and_broccoli": 2706738,  # Beef and broccoli
    "chow_mein": 2706687,  # Chicken or turkey chow mein or chop suey with noodles
    "spring_rolls": 2708702,  # Egg roll, with beef and/or pork
    "egg_fried_rice": 2708951,  # Rice, fried, meatless
    "wonton_soup": 2709160,  # Soup, wonton
    "hot_and_sour_soup": 2707136,  # Soup, hot and sour
    "pad_thai": 2708807,  # Pad Thai with seafood
    "miso_soup": 2707455,  # Soup, miso or tofu
    "edamame": 2707436,  # Edamame, cooked
    "dumplings": 2708708,  # Wonton, dumpling or pot sticker, steamed
}


def fetch_all(ids: dict[str, int]) -> dict[str, dict]:
    out = {}
    for name, fdc_id in ids.items():
        try:
            out[name] = fetch_food(fdc_id)
        except USDAError as e:
            sys.exit(f"{name} (FDC {fdc_id}): {e.error}")  # never write a partial file
        print(f"{name:<22} {out[name]['description'][:55]:<55} {out[name]['per_100g']}")
    return out


def main() -> None:
    today = date.today().isoformat()
    foods = fetch_all({name: fdc_id for name, (fdc_id, _) in EXTRA_FOODS.items()})
    for name, (_, aliases) in EXTRA_FOODS.items():
        foods[name]["aliases"] = aliases
    extra = {
        "_about": f"Per-100g USDA values for ingredients the MenuSnap knowledge base adds to Project 1's "
                  f"pinned list. Fetched by FDC ID on {today} by scripts/build_usda_extras.py.",
        "foods": foods,
    }
    (ROOT / "data" / "extra_foods.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    refs = {
        "_about": f"USDA FNDDS mixed-dish values per 100 g, fetched on {today} by scripts/build_usda_extras.py. "
                  "Used only by the offline eval as an independent reference.",
        "references": fetch_all(FNDDS_REFERENCES),
    }
    (ROOT / "data" / "fndds_references.json").write_text(json.dumps(refs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote data/extra_foods.json and data/fndds_references.json")


if __name__ == "__main__":
    try:  # Windows consoles default to cp1252, which cannot print Chinese dish names
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):  # not a reconfigurable text stream: keep it as is
        pass
    main()
