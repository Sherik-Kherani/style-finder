"""Make a picture per outfit photo: the photo, each detected item, and its top matches.
Use it to check quality by eye and to create screenshots for your README.

Usage: python outfit_report.py my_outfits/            (writes to docs/outfits/)
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from engine import DATA, StyleIndex, load_image
from garments import GarmentDetector, search_outfit
from app import MODEL, BACKEND

CELL = 160


def tile(img, label):
    canvas = Image.new("RGB", (CELL, CELL + 18), "white")
    img = img.copy()
    img.thumbnail((CELL, CELL))
    canvas.paste(img, ((CELL - img.width) // 2, (CELL - img.height) // 2))
    ImageDraw.Draw(canvas).text((4, CELL + 3), label[:26], fill="black")
    return canvas


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    out = Path("docs/outfits")
    out.mkdir(parents=True, exist_ok=True)
    index, detector = StyleIndex.load(MODEL, backend=BACKEND), GarmentDetector()
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        photo = load_image(path)
        # results = search_outfit(index, detector, photo, k=4)
        results = search_outfit(index, detector, photo, k=4,
                        gender=["Men", "Women", "Unisex"])
        if not results:
            print(f"{path.name}: nothing detected")
            continue
        sheet = Image.new("RGB", (CELL * 6, (CELL + 18) * len(results)), "white")
        for row, (item, matches) in enumerate(results):
            y = row * (CELL + 18)
            sheet.paste(tile(item["image"], item["group"]), (0, y))
            for col, m in enumerate(matches.itertuples(), 1):
                sheet.paste(tile(load_image(DATA / m.image), m.productDisplayName), (col * CELL, y))
        header = tile(photo, path.name).resize((CELL, CELL + 18))
        sheet.paste(header, (CELL * 5, 0))
        sheet.save(out / f"{path.stem}.png")
        print(f"{path.name}: {[item['group'] for item, _ in results]}")
