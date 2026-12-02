"""Step 1 (Parse): menu photo or typed shortlist -> structured dishes (and any goals written in).

Both inputs go through the same structured-output call (Pydantic ParsedMenu via LiteLLM
response_format); a photo is sent to multimodal Gemini. Code, not the model, assigns dish ids.
For typed text, every price must appear in the text, or it is dropped: prices are never invented.
"""

import base64
import re

from menusnap.llm import LLMError, Trace, structured
from menusnap.schemas import Dish, ParsedMenu

PARSE_PROMPT = """Extract the dishes from this restaurant menu. The menu may be in Chinese, English or
both, or another Asian language.
- name_original: the dish name exactly as written (keep the original script; if both Chinese and
  English are printed for one dish, put the Chinese here).
- name_en: the English name as printed, or your translation if no English is printed.
- description: only what is printed under/next to the dish. Empty string if nothing is printed.
- price: the number printed for that dish, or null if no price is printed for it. Never guess a price.
- Skip section headers, drinks-only notes and anything that is not a dish.
- legible: false if you cannot read the dish names reliably (blurry, cut off, too dark, not a menu).
  Put what was unclear in issues.
- goals: only if the user wrote goals or preferences (e.g. "under 700 kcal", "no pork").
Do not invent dishes, prices, descriptions or ingredients."""

MAX_DISHES = 40


def parse_menu(llm, trace: Trace, text: str | None = None, image: bytes | None = None,
               mime: str = "image/png") -> tuple[list[Dish], ParsedMenu, list[str]]:
    """Return (dishes with ids, the raw parsed menu, warnings)."""
    if not text and not image:
        raise ValueError("Give a menu photo or a typed list of dishes.")
    content: list[dict] = [{"type": "text", "text": PARSE_PROMPT}]
    if image:
        b64 = base64.b64encode(image).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        if text:
            content.append({"type": "text", "text": "The user also typed:\n" + text})
    else:
        content.append({"type": "text", "text": "Menu text:\n" + text})
    parsed = structured(llm, trace, "parse", [{"role": "user", "content": content}], ParsedMenu)
    dishes, warnings = clean_dishes(parsed, source_text=None if image else text)
    return dishes, parsed, warnings


def _price_in_text(price: float, text: str) -> bool:
    candidates = {f"{price:g}", f"{price:.2f}", f"{price:.1f}"}
    if price == int(price):
        candidates.add(str(int(price)))
    return any(re.search(rf"(?<![\d.]){re.escape(c)}(?![\d])", text) for c in candidates)


def clean_dishes(parsed: ParsedMenu, source_text: str | None = None) -> tuple[list[Dish], list[str]]:
    """Assign ids, drop empties and duplicates, and drop prices that are not in typed text."""
    dishes, warnings, seen = [], [], set()
    for raw in parsed.dishes:
        name_original = raw.name_original.strip()
        name_en = raw.name_en.strip() or name_original
        if not name_original:
            continue
        key = (name_original.lower(), name_en.lower())
        if key in seen:
            continue
        seen.add(key)
        price = raw.price
        if price is not None and (price <= 0 or price > 10000):
            warnings.append(f"Ignored an unusable price ({price}) for {name_en}.")
            price = None
        if price is not None and source_text is not None and not _price_in_text(price, source_text):
            warnings.append(f"Dropped the price {price:g} for {name_en}: it is not in the text you typed.")
            price = None
        dishes.append(Dish(id=f"d{len(dishes) + 1}", name_original=name_original, name_en=name_en,
                           description=raw.description.strip(), price=price))
        if len(dishes) >= MAX_DISHES:
            warnings.append(f"Only the first {MAX_DISHES} dishes were used.")
            break
    return dishes, warnings


class ParseFailed(Exception):
    pass


def needs_clarification(parsed: ParsedMenu | None, dishes: list[Dish]) -> str | None:
    """A message asking the user for a better photo or typed dishes, or None if usable."""
    if parsed is not None and not parsed.legible:
        issues = "; ".join(parsed.issues) or "the menu was hard to read"
        return f"I couldn't read the menu reliably ({issues}). Please retake the photo closer and in good light, or type the dish names."
    if not dishes:
        return "I didn't find any dishes. Please upload a clearer menu photo or type a few dish names (one per line, prices optional)."
    return None


__all__ = ["parse_menu", "clean_dishes", "needs_clarification", "LLMError"]
