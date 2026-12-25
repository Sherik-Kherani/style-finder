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


def test_list_filter():
    idx = make_index()
    idx.catalog["articleType"] = ["shirt", "jeans"] * 9
    got = idx.search(text="red", k=3, filters={"articleType": ["jeans", "shoes"]})
    assert set(got["articleType"]) == {"jeans"}


def test_crops_from_labels():
    from garments import crops_from_labels
    ids = {0: "Background", 4: "Upper-clothes", 6: "Pants", 9: "Left-shoe", 10: "Right-shoe", 14: "Left-arm"}
    labels = np.zeros((100, 60), int)
    labels[10:40, 10:50] = 4                 # shirt
    labels[40:90, 20:40] = 6                 # pants
    labels[90:96, 10:18] = 9                 # left shoe
    labels[90:96, 40:48] = 10                # right shoe
    labels[10:40, 0:5] = 14                  # arm (not clothing: ignored)
    labels[0:1, 0:2] = 6                     # tiny speck of "pants": below min_area, but merged
    img = Image.new("RGB", (60, 100), (10, 200, 10))
    items = {i["group"]: i for i in crops_from_labels(img, labels, ids)}
    assert set(items) == {"Upper body", "Pants", "Shoes"}
    x0, y0, x1, y1 = items["Shoes"]["box"]
    assert x0 <= 10 and x1 >= 48                       # one box covers BOTH shoes
    assert items["Upper body"]["image"].getpixel((0, 0)) in [(255, 255, 255), (10, 200, 10)]
    tiny = crops_from_labels(img, labels, ids, min_area=0.5)
    assert tiny == []                                  # everything below the area limit


def test_search_outfit_with_fake_detector():
    from garments import search_outfit

    class FakeDetector:
        labels = {0: "Background", 4: "Upper-clothes", 6: "Pants"}

        def label_map(self, image):
            m = np.zeros((image.height, image.width), int)
            m[: image.height // 2] = 4
            m[image.height // 2:] = 6
            return m

    idx = make_index()
    idx.catalog["articleType"] = "shirt"
    out = search_outfit(idx, FakeDetector(), swatch("red"), k=2, restrict_types=True)
    assert [item["group"] for item, _ in out] == ["Upper body", "Pants"] or \
           {item["group"] for item, _ in out} == {"Upper body", "Pants"}
    for item, matches in out:
        assert len(matches) == 2
