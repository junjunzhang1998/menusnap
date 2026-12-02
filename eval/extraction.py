"""Score menu extraction against ground truth: dish precision/recall and price accuracy."""

from menusnap.retrieval import normalize


def _same_dish(pred: dict, truth: dict) -> bool:
    p_names = {normalize(pred.get("name_original", "")), normalize(pred.get("name_en", ""))} - {""}
    t_names = {normalize(truth["name_original"]), normalize(truth.get("name_en", ""))} - {""}
    if p_names & t_names:
        return True
    # Small spelling differences: one name contains the other (e.g. "kung pao chicken" / "kung pao chicken (spicy)").
    return any(a in b or b in a for a in p_names for b in t_names if min(len(a), len(b)) >= 2)


def score_extraction(predicted: list[dict], truth: list[dict]) -> dict:
    used, matched = set(), []
    for p in predicted:
        for j, t in enumerate(truth):
            if j not in used and _same_dish(p, t):
                used.add(j)
                matched.append((p, t))
                break
    tp = len(matched)
    price_correct = sum(1 for p, t in matched if (p.get("price") is None and t.get("price") is None) or
                        (p.get("price") is not None and t.get("price") is not None and abs(p["price"] - t["price"]) < 0.011))
    invented_prices = sum(1 for p, t in matched if p.get("price") is not None and t.get("price") is None)
    return {
        "predicted": len(predicted),
        "truth": len(truth),
        "matched": tp,
        "precision": round(tp / len(predicted), 3) if predicted else 0.0,
        "recall": round(tp / len(truth), 3) if truth else 0.0,
        "price_accuracy": round(price_correct / tp, 3) if tp else 0.0,
        "invented_prices": invented_prices,
        "missed": [t["name_original"] for j, t in enumerate(truth) if j not in used],
    }
