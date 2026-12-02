"""Parsing: structured output, ids by code, no invented prices, unclear images."""

from menusnap.llm import FakeLLM, Trace
from menusnap.parse import clean_dishes, needs_clarification, parse_menu
from menusnap.schemas import ParsedDish, ParsedMenu


def menu(*dishes, legible=True, issues=()):
    return ParsedMenu(dishes=[ParsedDish(**d) for d in dishes], legible=legible, issues=list(issues))


def test_ids_are_assigned_by_code_and_duplicates_dropped():
    parsed = menu({"name_original": "牛肉面", "name_en": "Beef noodle soup", "price": 14.5},
                  {"name_original": "牛肉面", "name_en": "Beef noodle soup", "price": 14.5},
                  {"name_original": "葱油饼", "name_en": "Scallion pancake", "price": None})
    dishes, _ = clean_dishes(parsed)
    assert [d.id for d in dishes] == ["d1", "d2"]
    assert dishes[1].price is None


def test_price_not_in_typed_text_is_dropped():
    text = "牛肉面 Beef noodle soup 14.50\n葱油饼 scallion pancake"
    parsed = menu({"name_original": "牛肉面", "name_en": "Beef noodle soup", "price": 14.5},
                  {"name_original": "葱油饼", "name_en": "Scallion pancake", "price": 6.0})
    dishes, warnings = clean_dishes(parsed, source_text=text)
    assert dishes[0].price == 14.5  # "14.50" is in the text
    assert dishes[1].price is None
    assert "not in the text" in warnings[0]


def test_integer_price_in_text_is_kept():
    dishes, _ = clean_dishes(menu({"name_original": "宫保鸡丁", "name_en": "Kung pao chicken", "price": 38.0}),
                             source_text="宫保鸡丁 38")
    assert dishes[0].price == 38.0


def test_unclear_image_asks_for_better_input():
    ask = needs_clarification(menu(legible=False, issues=["blurry"]), [])
    assert "blurry" in ask and "type the dish names" in ask
    assert needs_clarification(menu(legible=True), []) is not None
    assert needs_clarification(menu({"name_original": "x", "name_en": "x"}), clean_dishes(menu({"name_original": "x", "name_en": "x"}))[0]) is None


def test_image_is_sent_as_multimodal_content():
    seen = {}

    def handler(stage, messages, rf, tools):
        seen["content"] = messages[0]["content"]
        seen["schema"] = rf
        return menu({"name_original": "Pho", "name_en": "Pho", "price": None})

    dishes, parsed, _ = parse_menu(FakeLLM(handler), Trace(), image=b"\x89PNG fake", mime="image/png")
    kinds = [part["type"] for part in seen["content"]]
    assert kinds == ["text", "image_url"]
    assert seen["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert seen["schema"] is ParsedMenu
    assert dishes[0].name_en == "Pho"
