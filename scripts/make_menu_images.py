"""Draw synthetic menu photos with PIL for the extraction eval, plus the demo image for the UI.

Writes eval/images/*.png, eval/images/ground_truth.json and static/demo_menu.png (the web UI's demo
photo, a separate two-column menu). Use --demo-only to redraw just the demo photo.
The restaurant names are made up. Needs a font with Chinese glyphs: on Windows DengXian or Noto
Sans SC is found automatically; elsewhere set MENUSNAP_CJK_FONT to a .ttf/.otf/.ttc path.
Run:  uv run python scripts/make_menu_images.py [--demo-only]
"""

import json
import os
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "images"
FONT_CANDIDATES = [os.environ.get("MENUSNAP_CJK_FONT", ""), "C:/Windows/Fonts/Deng.ttf", "C:/Windows/Fonts/NotoSansSC-VF.ttf",
                   "/System/Library/Fonts/PingFang.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
BOLD_CANDIDATES = ["C:/Windows/Fonts/Dengb.ttf"] + FONT_CANDIDATES


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for path in (BOLD_CANDIDATES if bold else FONT_CANDIDATES):
        if path and Path(path).exists():
            return ImageFont.truetype(path, size)
    raise SystemExit("No font with Chinese glyphs found; set MENUSNAP_CJK_FONT.")


MENUS = {
    "menu_bilingual": {
        "title": ("莲花小馆", "Lotus Kitchen"), "currency": "$",
        "sections": [
            ("汤 Soups", [("酸辣汤", "Hot & Sour Soup", 5.50, "")]),
            ("主菜 Entrées", [
                ("宫保鸡丁", "Kung Pao Chicken", 15.95, "Diced chicken, peanuts, dried chili"),
                ("西兰花牛肉", "Beef with Broccoli", 16.95, ""),
                ("麻婆豆腐", "Mapo Tofu", 12.95, "Spicy Sichuan tofu with minced beef"),
                ("椒盐虾", "Salt & Pepper Shrimp", 19.95, ""),
                ("蒜蓉炒青菜", "Garlic Bok Choy", 11.95, ""),
            ]),
            ("饭 Rice", [("蛋炒饭", "Egg Fried Rice", 10.95, ""), ("米饭", "Steamed Rice", 2.00, "")]),
        ],
    },
    "menu_chinese": {
        "title": ("老街面馆", ""), "currency": "¥",
        "sections": [
            ("面食", [("红烧牛肉面", "", 32, ""), ("担担面", "", 26, ""), ("小笼包", "", 28, "")]),
            ("小吃", [("葱油饼", "", 12, ""), ("拍黄瓜", "", 14, ""), ("红烧肉", "", 48, "")]),
        ],
    },
    "menu_english": {
        "title": ("", "Saigon & Bangkok Noodle Bar"), "currency": "$",
        "sections": [
            ("Noodles", [("Pho Bo", "Pho Bo", 13.95, "Rice noodles, sliced beef, clear broth"),
                         ("Pad Thai", "Pad Thai", 14.95, "Shrimp, egg, tofu, peanuts"),
                         ("Beef Chow Fun", "Beef Chow Fun", 15.50, "")]),
            ("Small Plates", [("Fried Spring Rolls (3)", "Fried Spring Rolls (3)", 6.95, ""),
                              ("Edamame", "Edamame", 5.00, "Lightly salted"),
                              ("Miso Soup", "Miso Soup", 3.50, "")]),
        ],
    },
    "menu_missing_prices": {
        "title": ("樱花食堂", "Sakura Canteen"), "currency": "$",
        "sections": [
            ("Specials 特选", [("椒盐虾", "Salt & Pepper Shrimp", None, "Market price 时价"),
                               ("三文鱼刺身", "Salmon Sashimi", None, ""),
                               ("海南鸡饭", "Hainanese Chicken Rice", 13.50, "")]),
            ("Bowls 饭类", [("照烧鸡饭", "Teriyaki Chicken Bowl", 12.95, ""), ("味噌汤", "Miso Soup", 3.50, "")]),
        ],
    },
}


# The demo photo in the web UI: a larger two-column menu of everyday dishes from Chinese restaurants,
# all of them in the recipe knowledge base. 24 dishes, at the optimizer's 24-candidate limit.
# It is not part of the extraction eval, so changing it does not change any eval result.
DEMO_MENU = {
    "title": ("福满楼", "Fortune House · Sichuan & Cantonese Kitchen"), "currency": "$",
    "columns": [
        [
            ("凉菜 Cold Starters", [("拍黄瓜", "Smashed Cucumber", 7.95, "Garlic, black vinegar, chili oil"),
                                    ("盐水毛豆", "Salted Edamame", 6.50, "")]),
            ("点心 Dim Sum", [("小笼包 (6)", "Xiaolongbao Soup Dumplings", 10.95, "Pork, ginger, rich broth"),
                              ("猪肉白菜水饺 (10)", "Pork & Cabbage Dumplings", 11.95, ""),
                              ("叉烧包 (3)", "Char Siu Bao", 8.95, "Steamed BBQ pork buns"),
                              ("葱油饼", "Scallion Pancake", 7.95, "")]),
            ("汤 Soups", [("酸辣汤", "Hot & Sour Soup", 6.50, ""),
                          ("鲜虾馄饨汤", "Shrimp Wonton Soup", 9.95, "")]),
            ("川菜 Sichuan", [("麻婆豆腐", "Mapo Tofu", 14.95, "Silken tofu, minced beef, Sichuan pepper · spicy"),
                              ("宫保鸡丁", "Kung Pao Chicken", 16.95, "Peanuts, dried chili · spicy"),
                              ("鱼香茄子", "Fish-Fragrant Eggplant", 14.95, "Garlic, pickled chili, sweet-sour sauce"),
                              ("干煸四季豆", "Dry-Fried Green Beans", 13.95, "")]),
        ],
        [
            ("粤菜 Cantonese", [("椒盐虾", "Salt & Pepper Shrimp", 21.95, "Wok-fried with garlic and chili"),
                                ("蜜汁叉烧", "Honey BBQ Pork (Char Siu)", 17.95, ""),
                                ("干炒牛河", "Beef Chow Fun", 16.95, "Flat rice noodles, bean sprouts")]),
            ("家常菜 Home-Style", [("番茄炒蛋", "Tomato & Egg Stir-Fry", 12.95, ""),
                                   ("红烧肉", "Red-Braised Pork Belly", 18.95, "Shanghai style, soy and rock sugar"),
                                   ("青椒肉丝", "Shredded Pork with Green Pepper", 15.95, ""),
                                   ("蒜蓉炒青菜", "Garlic Stir-Fried Greens", 12.95, "")]),
            ("面饭 Noodles & Rice", [("红烧牛肉面", "Braised Beef Noodle Soup", 15.95, "Hand-pulled noodles, beef shank"),
                                     ("担担面", "Dan Dan Noodles", 13.95, "Pork, sesame, chili oil · spicy"),
                                     ("蛋炒饭", "Egg Fried Rice", 11.95, ""),
                                     ("白粥", "Plain Congee", 5.50, ""),
                                     ("白米饭", "Steamed Rice", 2.50, "")]),
        ],
    ],
}


def draw_demo_menu(spec: dict) -> Image.Image:
    """Two columns, each a list of (section header, dishes): Chinese name, English name, price, note."""
    width, margin, gutter = 1500, 60, 70
    col_w = (width - 2 * margin - gutter) // 2

    def col_height(sections):
        return sum(62 + sum(96 if desc else 66 for *_, desc in items) for _, items in sections)

    height = 250 + max(col_height(c) for c in spec["columns"]) + 70
    img = Image.new("RGB", (width, height), (250, 245, 232))
    d = ImageDraw.Draw(img)
    red, ink, note = (150, 40, 30), (30, 25, 20), (110, 95, 80)
    d.rectangle([20, 20, width - 20, height - 20], outline=red, width=4)
    d.rectangle([32, 32, width - 32, height - 32], outline=(190, 150, 120), width=1)
    zh, en = spec["title"]
    d.text((width // 2, 58), zh, font=font(64, True), fill=red, anchor="mt")
    d.text((width // 2, 140), en, font=font(32, True), fill=(60, 40, 30), anchor="mt")
    d.line([width // 2 - 200, 196, width // 2 + 200, 196], fill=red, width=2)
    d.line([width // 2, 230, width // 2, height - 60], fill=(210, 185, 160), width=1)
    for ci, sections in enumerate(spec["columns"]):
        x0 = margin + ci * (col_w + gutter)
        x1 = x0 + col_w
        y = 235
        for header, items in sections:
            d.text((x0, y), header, font=font(30, True), fill=red)
            d.line([x0, y + 42, x1, y + 42], fill=(190, 150, 120), width=2)
            y += 58
            for orig, eng, price, desc in items:
                d.text((x0, y), orig, font=font(27, True), fill=ink)
                ox = x0 + d.textlength(orig, font=font(27, True)) + 14
                d.text((ox, y + 3), eng, font=font(24), fill=ink)
                d.text((x1, y), f"{spec['currency']}{price:.2f}", font=font(27, True), fill=ink, anchor="ra")
                if desc:
                    d.text((x0 + 6, y + 36), desc, font=font(19), fill=note)
                y += 96 if desc else 66
            y += 4
    return img


def demo_truth(spec: dict) -> list[dict]:
    return [{"name_original": o, "name_en": e, "price": p}
            for col in spec["columns"] for _, items in col for o, e, p, _ in items]


def write_demo() -> None:
    img = photo_effects(draw_demo_menu(DEMO_MENU), seed=7)
    img.save(ROOT / "static" / "demo_menu.png", optimize=True)
    print(f"Wrote static/demo_menu.png ({len(demo_truth(DEMO_MENU))} dishes, {img.width}x{img.height})")


def draw_menu(spec: dict) -> Image.Image:
    width, margin = 900, 60
    rows = sum(len(items) for _, items in spec["sections"])
    height = 230 + 70 * len(spec["sections"]) + 78 * rows
    img = Image.new("RGB", (width, height), (250, 245, 232))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, width - 20, height - 20], outline=(150, 40, 30), width=4)
    zh, en = spec["title"]
    y = 50
    if zh:
        d.text((width // 2, y), zh, font=font(54, True), fill=(150, 40, 30), anchor="mt")
        y += 70
    if en:
        d.text((width // 2, y), en, font=font(34, True), fill=(60, 40, 30), anchor="mt")
        y += 50
    y += 20
    for header, items in spec["sections"]:
        d.text((margin, y), header, font=font(32, True), fill=(150, 40, 30))
        d.line([margin, y + 44, width - margin, y + 44], fill=(190, 150, 120), width=2)
        y += 62
        for orig, eng, price, desc in items:
            label = orig if not eng or eng == orig else f"{orig}  {eng}"
            d.text((margin, y), label, font=font(30), fill=(30, 25, 20))
            if price is not None:
                p = f"{spec['currency']}{price:.2f}" if spec["currency"] == "$" else f"{spec['currency']}{price:g}"
                d.text((width - margin, y), p, font=font(30, True), fill=(30, 25, 20), anchor="ra")
            if desc:
                d.text((margin + 10, y + 38), desc, font=font(21), fill=(110, 95, 80))
            y += 78
    return img


def photo_effects(img: Image.Image, seed: int) -> Image.Image:
    """A little rotation and noise so it looks less like a screenshot."""
    rnd = random.Random(seed)
    img = img.rotate(rnd.uniform(-1.5, 1.5), expand=True, fillcolor=(70, 60, 55))
    return img.filter(ImageFilter.GaussianBlur(0.6))


def truth(spec: dict) -> list[dict]:
    out = []
    for _, items in spec["sections"]:
        for orig, eng, price, _ in items:
            out.append({"name_original": orig, "name_en": eng or orig, "price": price})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gt = {}
    for i, (name, spec) in enumerate(MENUS.items()):
        img = photo_effects(draw_menu(spec), seed=i)
        img.save(OUT / f"{name}.png", optimize=True)
        gt[name] = {"file": f"{name}.png", "legible": True, "dishes": truth(spec)}
    # An unreadable photo: the bilingual menu, small, very blurred and dark. Expect legible=false.
    blurry = draw_menu(MENUS["menu_bilingual"]).resize((300, 330)).filter(ImageFilter.GaussianBlur(4))
    blurry = Image.eval(blurry, lambda v: int(v * 0.35))
    blurry.save(OUT / "menu_blurry.png", optimize=True)
    gt["menu_blurry"] = {"file": "menu_blurry.png", "legible": False, "dishes": truth(MENUS["menu_bilingual"])}
    (OUT / "ground_truth.json").write_text(json.dumps({"_about": "Ground truth for the synthetic menus drawn by scripts/make_menu_images.py.",
                                                       "images": gt}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(gt)} images to eval/images")
    write_demo()


if __name__ == "__main__":
    try:  # Windows consoles default to cp1252, which cannot print Chinese dish names
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):  # not a reconfigurable text stream: keep it as is
        pass
    if "--demo-only" in sys.argv:
        write_demo()
    else:
        main()
