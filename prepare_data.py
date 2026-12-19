"""Create data/catalog.csv from a public dataset or your own image folder."""
import argparse
import shutil

import pandas as pd

from engine import DATA, load_image

COLUMNS = ["id", "productDisplayName", "gender", "articleType", "baseColour", "usage", "season"]
CLOTHING = ["Apparel", "Footwear", "Accessories"]


def from_huggingface(limit):
    from datasets import load_dataset
    ds = load_dataset("ashraq/fashion-product-images-small", split="train")
    meta = ds.remove_columns("image").to_pandas()
    keep = meta[meta["masterCategory"].isin(CLOTHING)]
    keep = keep.sample(min(limit, len(keep)), random_state=42)
    rows = []
    for i, row in keep.iterrows():
        path = DATA / "images" / f"{row['id']}.jpg"
        load_image(ds[int(i)]["image"]).save(path, quality=95)
        rows.append({**{c: row[c] for c in COLUMNS}, "image": f"images/{path.name}"})
    return rows


def from_folder(folder):
    from pathlib import Path
    rows = []
    for n, src in enumerate(sorted(Path(folder).rglob("*"))):
        if src.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        name = f"{n}{src.suffix.lower()}"
        shutil.copy(src, DATA / "images" / name)
        rows.append({**{c: "" for c in COLUMNS}, "id": n,
                     "productDisplayName": src.stem.replace("_", " ").replace("-", " "),
                     "image": f"images/{name}"})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", help="index your own images instead of the public dataset")
    ap.add_argument("--limit", type=int, default=5000)
    args = ap.parse_args()
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    rows = from_folder(args.folder) if args.folder else from_huggingface(args.limit)
    if not rows:
        raise SystemExit("No images found.")
    pd.DataFrame(rows).to_csv(DATA / "catalog.csv", index=False)
    print(f"Saved {len(rows)} items to {DATA / 'catalog.csv'}")
