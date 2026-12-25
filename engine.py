"""Multimodal retrieval: CLIP puts images and text in one vector space."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from vectorstore import NumpyStore, make_store

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FILTERS = ("gender", "articleType", "baseColour")


def normalize(v):
    v = np.asarray(v, dtype="float32")
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


MODELS = {
    "b32": "openai/clip-vit-base-patch32",
    "b16": "openai/clip-vit-base-patch16",
    "fashion": "patrickjohncyh/fashion-clip",
}


def pad_to_square(img, fill=(255, 255, 255)):
    """Add white borders so CLIP never crops off the top or bottom."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


class ClipEncoder:
    def __init__(self, name="openai/clip-vit-base-patch32"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(name)

    def _to_tensor(self, out):
        # Some library versions return a wrapper object instead of a tensor
        return out if self.torch.is_tensor(out) else out.pooler_output

    def images(self, images, batch_size=32):
        chunks = []
        for i in range(0, len(images), batch_size):
            batch = [pad_to_square(im) for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                feats = self._to_tensor(self.model.get_image_features(**inputs))
            chunks.append(feats.cpu().numpy())
        return normalize(np.vstack(chunks))

    def text(self, texts):
        inputs = self.processor(text=list(texts), return_tensors="pt",
                                padding=True, truncation=True).to(self.device)
        with self.torch.no_grad():
            feats = self._to_tensor(self.model.get_text_features(**inputs))
        return normalize(feats.cpu().numpy())


def load_image(path_or_image):
    img = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    return ImageOps.exif_transpose(img).convert("RGB")  # fixes sideways phone photos


def crop_region(img, region):
    """Catalogue photos show one item, so let the user focus on one part of an outfit."""
    w, h = img.size
    if region == "Top half":
        return img.crop((0, 0, w, max(1, int(h * 0.6))))
    if region == "Bottom half":
        return img.crop((0, int(h * 0.4), w, h))
    return img



class StyleIndex:
    def __init__(self, catalog, vectors, encoder, store=None):
        if len(catalog) != len(vectors):
            raise ValueError("Catalogue and vectors differ in length. Re-run build_index.py")
        self.catalog = catalog.reset_index(drop=True)
        self.vectors = vectors
        self.encoder = encoder
        self.store = store or NumpyStore(vectors)
        # A fixed sample of the catalogue, used to standardise scores cheaply (see search)
        rng = np.random.default_rng(0)
        self.sample = rng.choice(len(vectors), min(2000, len(vectors)), replace=False)

    @classmethod
    def load(cls, model="b32", backend="numpy", encoder=None, data=DATA):
        catalog = pd.read_csv(data / "catalog.csv").fillna("")
        vectors = np.load(data / f"vectors_{model}.npy")
        return cls(catalog, vectors, encoder or ClipEncoder(MODELS[model]),
                   make_store(backend, vectors))

    def search(self, image=None, text="", image_weight=0.6, k=8, filters=None):
        text = (text or "").strip()
        queries = []  # (weight, query vector)
        if image is not None:
            queries.append((image_weight, self.encoder.images([load_image(image)])[0]))
        if text:
            queries.append((1 - image_weight if image is not None else 1.0,
                            self.encoder.text([text])[0]))
        if not queries:
            raise ValueError("Give an image, a description, or both.")

        mask = np.ones(len(self.catalog), dtype=bool)
        for column, value in (filters or {}).items():
            if value and value != "Any" and column in self.catalog:
                if isinstance(value, (list, tuple, set)):      # any of several values
                    mask &= self.catalog[column].isin(list(value)).to_numpy()
                else:
                    mask &= (self.catalog[column] == value).to_numpy()

        # 1) Ask the vector store for the best n candidates per query.
        #    Filters are applied afterwards, so widen the search until enough candidates pass.
        n = max(50, k * 10)
        while True:
            found = np.unique(np.concatenate([self.store.search(q, n)[0] for _, q in queries]))
            candidates = found[mask[found]]
            if len(candidates) >= k or n >= len(self.catalog):
                break
            n *= 4

        # 2) Score only the candidates exactly, then mix the scores.
        scores = np.zeros(len(candidates))
        for weight, q in queries:
            s = self.vectors[candidates] @ q
            if len(queries) > 1:
                # Image-image cosines run higher than text-image ones, so standardise
                # each (using a catalogue sample) before mixing.
                ref = self.vectors[self.sample] @ q
                s = (s - ref.mean()) / (ref.std() + 1e-8)
            scores += weight * s
        order = np.argsort(-scores, kind="stable")[:k]
        best = candidates[order]
        return self.catalog.iloc[best].assign(score=scores[order])
