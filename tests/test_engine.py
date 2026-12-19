"""Tests with a colour-based stand-in for CLIP, so no model download is needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import StyleIndex, crop_region, normalize  # noqa: E402
from evaluate import image_precision, text_precision  # noqa: E402

RGB = {"red": (220, 20, 20), "green": (20, 200, 20), "blue": (20, 20, 220)}


class FakeEncoder:
    def images(self, images):
        return normalize([np.asarray(i).reshape(-1, 3).mean(0) for i in images])

    def text(self, texts):
        return normalize([next(v for k, v in RGB.items() if k in t.lower()) for t in texts])


def swatch(colour):
    return Image.new("RGB", (20, 20), RGB[colour])


def make_index():
    names = [c for c in RGB for _ in range(6)]
    catalog = pd.DataFrame({
        "productDisplayName": names, "baseColour": names, "articleType": "shirt",
        "gender": ["Men", "Women"] * 9})
    enc = FakeEncoder()
    return StyleIndex(catalog, enc.images([swatch(c) for c in names]), enc)


def test_image_and_text_search():
    idx = make_index()
    assert set(idx.search(swatch("red"), k=6)["baseColour"]) == {"red"}
    assert set(idx.search(text="blue", k=6)["baseColour"]) == {"blue"}


def test_weight_moves_results():
    idx = make_index()
    assert idx.search(swatch("red"), "blue", image_weight=0.9, k=1).iloc[0]["baseColour"] == "red"
    assert idx.search(swatch("red"), "blue", image_weight=0.1, k=1).iloc[0]["baseColour"] == "blue"


def test_filters_and_empty():
    idx = make_index()
    assert set(idx.search(text="red", filters={"gender": "Women"})["gender"]) == {"Women"}
    assert idx.search(text="red", filters={"gender": "Boys"}).empty


def test_crop():
    img = Image.new("RGB", (10, 100))
    assert crop_region(img, "Top half").size == (10, 60)
    assert crop_region(img, "Bottom half").size == (10, 60)


def test_evaluation():
    idx = make_index()
    assert image_precision(idx, "baseColour") == 1.0
    assert text_precision(idx) == 1.0


def test_stores_agree_with_numpy():
    from vectorstore import FaissStore, NumpyStore
    rng = np.random.default_rng(1)
    vecs = normalize(rng.standard_normal((300, 32)))
    q = normalize(rng.standard_normal(32))
    ids_np, _ = NumpyStore(vecs).search(q, 10)
    ids_flat, _ = FaissStore(vecs, "flat").search(q, 10)
    assert list(ids_np) == list(ids_flat)
    ids_hnsw, _ = FaissStore(vecs, "hnsw").search(q, 10)
    assert len(set(ids_np) & set(ids_hnsw)) >= 8


def test_search_works_with_faiss_and_filters():
    from vectorstore import FaissStore
    idx = make_index()
    idx.store = FaissStore(idx.vectors, "flat")
    assert set(idx.search(text="red", k=6)["baseColour"]) == {"red"}
    women = idx.search(text="red", k=3, filters={"gender": "Women"})
    assert len(women) == 3 and set(women["gender"]) == {"Women"}
    assert idx.search(text="red", filters={"gender": "Boys"}).empty
