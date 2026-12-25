"""Embed every catalogue image once. Usage: python build_index.py b32|b16|fashion"""
import sys

import numpy as np
import pandas as pd

from engine import DATA, MODELS, ClipEncoder, load_image

BATCH = 64

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "b32"
    catalog = pd.read_csv(DATA / "catalog.csv")
    encoder = ClipEncoder(MODELS[model])
    chunks = []
    for start in range(0, len(catalog), BATCH):
        paths = catalog["image"].iloc[start:start + BATCH]
        chunks.append(encoder.images([load_image(DATA / p) for p in paths]))
        print(f"\r{min(start + BATCH, len(catalog))}/{len(catalog)}", end="", flush=True)
    np.save(DATA / f"vectors_{model}.npy", np.vstack(chunks))
    print(f"\nIndex ready: vectors_{model}.npy")
