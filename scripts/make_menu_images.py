"""Draw synthetic menu photos with PIL for the extraction eval, plus the demo image for the UI.

Writes eval/images/*.png, eval/images/ground_truth.json and static/demo_menu.png.
The restaurant names are made up. Needs a font with Chinese glyphs: on Windows DengXian or Noto
Sans SC is found automatically; elsewhere set MENUSNAP_CJK_FONT to a .ttf/.otf/.ttc path.
Run:  uv run python scripts/make_menu_images.py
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
        if name == "menu_bilingual":
            img.save(ROOT / "static" / "demo_menu.png", optimize=True)
    # An unreadable photo: the bilingual menu, small, very blurred and dark. Expect legible=false.
    blurry = draw_menu(MENUS["menu_bilingual"]).resize((300, 330)).filter(ImageFilter.GaussianBlur(4))
    blurry = Image.eval(blurry, lambda v: int(v * 0.35))
    blurry.save(OUT / "menu_blurry.png", optimize=True)
    gt["menu_blurry"] = {"file": "menu_blurry.png", "legible": False, "dishes": truth(MENUS["menu_bilingual"])}
    (OUT / "ground_truth.json").write_text(json.dumps({"_about": "Ground truth for the synthetic menus drawn by scripts/make_menu_images.py.",
                                                       "images": gt}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(gt)} images to eval/images and static/demo_menu.png")


if __name__ == "__main__":
    try:  # Windows consoles default to cp1252, which cannot print Chinese dish names
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):  # not a reconfigurable text stream: keep it as is
        pass
    main()
