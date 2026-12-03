"""Fetch USDA SR Legacy "Restaurant, Chinese, ..." records and save a small verified snapshot.

One-off helper, not used at request time. Needs USDA_API_KEY (read by Project 1's usda.py, never
written anywhere). Writes data/restaurant_portion_references.json.

What it stores per record: the MenuSnap dish it matches (or none), the match quality, USDA
description, FDC ID, data type, publication date, every food portion USDA lists (with the
number of samples behind it), energy and protein per 100 g with how USDA derived them, and the
energy/protein for one full "order" when USDA gives an order weight.

Match quality:
- direct: same dish (name and main ingredients) as a MenuSnap dish.
- partial: related dish; used with the stated limitation only.
- category_only: no MenuSnap dish, but the same kind of US Chinese restaurant entree. Used only
  as evidence about how much a restaurant entree order weighs, never as a dish's nutrition.
- unmatched: not comparable (listed so nothing is silently dropped).

Important: USDA's kcal/protein per 100 g for several of these records are the same numbers as the
FNDDS references already used by eval/run_offline.py. The order weights are the new information.
The script records that overlap so it is never presented as new evidence.

Run from the repo root:  uv run python scripts/build_restaurant_references.py
"""

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p1"))  # Project 1's USDA client, unchanged

from usda import USDAError, _request  # noqa: E402

SEARCH_QUERIES = ["Restaurant, Chinese", "Restaurant Chinese chicken", "Restaurant Chinese beef", "Restaurant Chinese pork",
                  "Restaurant Chinese rice", "Restaurant Chinese soup", "Restaurant Chinese noodles", "Restaurant Chinese shrimp",
                  "Restaurant Chinese egg roll", "Restaurant Chinese dumpling"]

# FDC ID -> (MenuSnap dish id or None, match quality, limitation)
MATCHES = {
    167676: ("kung_pao_chicken", "direct", "US restaurant version; sauce, oil and peanut amounts not given."),
    167675: ("general_tsos_chicken", "direct", "US restaurant version."),
    168082: ("sweet_and_sour_pork", "direct", "US restaurant version; batter and sauce amounts not given."),
    168083: ("chow_mein", "direct", "Same name, but USDA's low energy density (85 kcal/100 g) suggests the saucy, vegetable-heavy "
                                    "American style; MenuSnap's recipe is noodle-heavy. Composition likely differs."),
    168072: ("beef_and_broccoli", "partial", "'Beef and vegetables' (mixed vegetables), not specifically broccoli."),
    167667: ("spring_rolls", "partial", "'Egg rolls, assorted': US egg rolls (thicker wrapper, mixed fillings). Piece weight only, no order weight."),
    167668: ("egg_fried_rice", "partial", "'Fried rice, without meat'. Only a cup weight, no order weight, so no evidence about order size."),
    167677: ("chow_mein", "partial", "'Vegetable lo mein, without meat': same noodle-plate category, but no meat. Order weight only; "
                                     "nutrition not comparable to chicken chow mein."),
    167678: (None, "category_only", "Chicken and vegetables: no MenuSnap dish; entree order weight only."),
    168080: (None, "category_only", "Shrimp and vegetables: no MenuSnap dish (salt and pepper shrimp is a different, fried dish)."),
    167679: (None, "category_only", "Orange chicken: no MenuSnap dish; entree order weight only."),
    168087: (None, "category_only", "Sesame chicken: no MenuSnap dish; entree order weight only."),
    167674: (None, "category_only", "Lemon chicken: no MenuSnap dish; entree order weight only."),
    168081: (None, "category_only", "Sweet and sour chicken: no MenuSnap dish (MenuSnap has sweet and sour pork)."),
    168084: (None, "unmatched", "Vegetable chow mein without meat or noodles: a different dish from noodle chow mein."),
}
ENERGY_IDS = (1008, 2047, 2048)
PROTEIN_ID = 1003


def nutrient(record: dict, ids) -> dict | None:
    ids = ids if isinstance(ids, tuple) else (ids,)
    for nid in ids:
        for n in record.get("foodNutrients", []):
            if n.get("nutrient", {}).get("id") == nid and n.get("amount") is not None:
                d = n.get("foodNutrientDerivation") or {}
                return {"per_100g": n["amount"], "unit": n["nutrient"].get("unitName"), "derivation": d.get("description"),
                        "data_points": n.get("dataPoints")}
    return None


def search_ids() -> dict[int, str]:
    """Every SR Legacy record whose description starts with 'Restaurant, Chinese'."""
    found = {}
    for q in SEARCH_QUERIES:
        result = _request("POST", "/foods/search", {"query": q, "dataType": ["SR Legacy"], "pageSize": 50}) or {}
        for f in result.get("foods", []):
            if f["description"].lower().startswith("restaurant, chinese"):
                found[f["fdcId"]] = f["description"]
    return found


def main() -> None:
    try:
        found = search_ids()
        missing = set(found) - set(MATCHES)
        if missing:
            sys.exit(f"New records not yet classified in MATCHES: {sorted(missing)}")
        fndds = json.loads((ROOT / "data" / "fndds_references.json").read_text(encoding="utf-8"))["references"]
        refs = []
        for fdc_id, (dish_id, quality, limitation) in MATCHES.items():
            rec = _request("GET", f"/food/{fdc_id}")
            energy, protein = nutrient(rec, ENERGY_IDS), nutrient(rec, PROTEIN_ID)
            portions = [{"description": p.get("modifier") or p.get("portionDescription"), "amount": p.get("amount"),
                         "gram_weight": p.get("gramWeight"), "data_points": p.get("dataPoints")}
                        for p in rec.get("foodPortions", [])]
            order = next((p for p in portions if p["description"] == "order"), None)
            entry = {
                "menusnap_dish_id": dish_id,
                "match_quality": quality,
                "limitations": limitation,
                "usda_description": rec["description"],
                "fdc_id": fdc_id,
                "data_type": rec.get("dataType"),
                "publication_date": rec.get("publicationDate"),
                "ndb_number": rec.get("ndbNumber"),
                "source_url": f"https://fdc.nal.usda.gov/food-details/{fdc_id}/nutrients",
                "kcal_per_100g": energy,
                "protein_per_100g": protein,
                "portions": portions,
                "order_portion": order,
                "per_order": None if not (order and energy and protein) else {
                    "grams": order["gram_weight"],
                    "kcal": round(order["gram_weight"] * energy["per_100g"] / 100),
                    "protein_g": round(order["gram_weight"] * protein["per_100g"] / 100, 1),
                },
            }
            # Overlap with the FNDDS benchmark already used offline: same dish and same density?
            f = fndds.get(dish_id) if dish_id else None
            if f and energy:
                same = abs(f["per_100g"]["calories_kcal"] - energy["per_100g"]) < 0.5
                entry["fndds_overlap"] = {"fndds_fdc_id": f["fdc_id"], "fndds_description": f["description"],
                                          "fndds_kcal_per_100g": f["per_100g"]["calories_kcal"],
                                          "same_kcal_density": same}
            refs.append(entry)
            print(f"{fdc_id} {quality:<13} {rec['description'][:55]:<55} order={order['gram_weight'] if order else '-'}")
    except USDAError as e:
        sys.exit(f"USDA unavailable: {e.error}")  # never write a partial file

    out = {
        "_about": (f"USDA FoodData Central SR Legacy 'Restaurant, Chinese' records, fetched by FDC ID on {date.today().isoformat()} "
                   "by scripts/build_restaurant_references.py. Values are as returned by the USDA API. Order weights are "
                   "calibration references for restaurant order size, not independent validation of MenuSnap. Several "
                   "kcal/100 g values equal the FNDDS references already used in the offline eval (see fndds_overlap)."),
        "search_queries": SEARCH_QUERIES,
        "records_found": len(found),
        "references": refs,
    }
    path = ROOT / "data" / "restaurant_portion_references.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(refs)} records to {path.relative_to(ROOT)}")


if __name__ == "__main__":
    try:  # Windows consoles default to cp1252, which cannot print Chinese dish names
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):  # not a reconfigurable text stream: keep it as is
        pass
    main()
