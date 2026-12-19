"""Multimodal retrieval: CLIP puts images and text in one vector space."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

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


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-8)


class StyleIndex:
    def __init__(self, catalog, vectors, encoder):
        if len(catalog) != len(vectors):
            raise ValueError("Catalogue and vectors differ in length. Re-run build_index.py")
        self.catalog = catalog.reset_index(drop=True)
        self.vectors = vectors
        self.encoder = encoder

    @classmethod
    def load(cls, model="b32", encoder=None, data=DATA):
        catalog = pd.read_csv(data / "catalog.csv").fillna("")
        vectors = np.load(data / f"vectors_{model}.npy")
        return cls(catalog, vectors, encoder or ClipEncoder(MODELS[model]))

    def search(self, image=None, text="", image_weight=0.6, k=8, filters=None):
        text = (text or "").strip()
        parts = []  # (weight, similarity to every catalogue item)
        if image is not None:
            q = self.encoder.images([load_image(image)])[0]
            parts.append((image_weight, self.vectors @ q))
        if text:
            q = self.encoder.text([text])[0]
            parts.append((1 - image_weight if image is not None else 1.0, self.vectors @ q))
        if not parts:
            raise ValueError("Give an image, a description, or both.")

        if len(parts) == 1:
            scores = parts[0][1]
        else:
            # Image-image cosines run much higher than text-image ones, so
            # standardise each before mixing or the text would barely count.
            scores = sum(w * zscore(s) for w, s in parts)

        mask = np.ones(len(self.catalog), dtype=bool)
        for column, value in (filters or {}).items():
            if value and value != "Any" and column in self.catalog:
                mask &= (self.catalog[column] == value).to_numpy()
        ids = np.flatnonzero(mask)
        best = ids[np.argsort(-scores[ids], kind="stable")[:k]]
        return self.catalog.iloc[best].assign(score=scores[best])
