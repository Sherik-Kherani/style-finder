"""Find each clothing item in an outfit photo, then search for each one separately.

How: a segmentation model labels every pixel ("this pixel is pants", "this is a shoe").
We cut one crop per item and run the normal Style Finder search on each crop.
"""
import numpy as np
from PIL import Image

from engine import load_image

SEG_MODEL = "mattmdjaga/segformer_b2_clothes"

GROUPS = {
    "Upper-clothes": "Upper body", "Dress": "Dress", "Pants": "Pants", "Skirt": "Skirt",
    "Left-shoe": "Shoes", "Right-shoe": "Shoes", "Bag": "Bag", "Hat": "Hat",
    "Scarf": "Scarf", "Belt": "Belt", "Sunglasses": "Sunglasses",
}

# Small by nature, so they get a lower area cutoff (40% of min_area) than big items.
SMALL_ITEMS = {"Shoes", "Belt", "Sunglasses", "Hat"}

# Optional: limit each group to catalogue clothing types that make sense for it.
# Names that do not exist in YOUR catalogue are ignored automatically (see allowed_types).
TYPE_HINTS = {
    "Upper body": ["Tshirts", "Shirts", "Tops", "Sweatshirts", "Sweaters", "Jackets",
                   "Kurtas", "Kurtis", "Tunics", "Blazers", "Waistcoat"],
    "Pants": ["Jeans", "Trousers", "Track Pants", "Shorts", "Leggings", "Capris", "Jeggings"],
    "Skirt": ["Skirts"],
    "Dress": ["Dresses", "Jumpsuit"],
    "Shoes": ["Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Flats",
              "Sandals", "Flip Flops", "Sports Sandals"],
    "Bag": ["Handbags", "Backpacks", "Clutches", "Messenger Bag", "Laptop Bag", "Duffel Bag"],
    "Hat": ["Caps", "Hat"],
    "Scarf": ["Scarves", "Stoles"],
    "Belt": ["Belts"],
    "Sunglasses": ["Sunglasses"],
}


class GarmentDetector:
    """Wraps the segmentation model. Loaded once; first call downloads it."""

    def __init__(self, name=SEG_MODEL):
        import torch
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = SegformerImageProcessor.from_pretrained(name)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(name).to(self.device).eval()
        self.labels = {int(i): n for i, n in self.model.config.id2label.items()}

    def label_map(self, image):
        """Return a (height, width) array: for every pixel, the id of the thing it belongs to."""
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits            # smaller than the photo
        logits = self.torch.nn.functional.interpolate(      # stretch back to photo size
            logits, size=image.size[::-1], mode="bilinear", align_corners=False)
        return logits.argmax(dim=1)[0].cpu().numpy()


def crops_from_labels(image, label_map, id2label, min_area=0.005, margin=0.04, whiten=True):
    """Turn a pixel-label map into one crop per clothing group (pure function: easy to test).

    min_area: ignore groups covering less than this share of the photo (removes noise).
    margin:   extra border around each item, as a share of the box size.
    whiten:   paint everything that is not the item white, like a catalogue photo.
    """
    rgb = np.asarray(image.convert("RGB"))
    height, width = label_map.shape
    masks = {}
    for idx, name in id2label.items():
        group = GROUPS.get(name)
        if group is not None:
            masks[group] = masks.get(group, np.zeros((height, width), bool)) | (label_map == idx)

    items = []
    for group, mask in masks.items():
        area = float(mask.mean())
        limit = min_area * 0.4 if group in SMALL_ITEMS else min_area
        if area < limit:
            continue
        ys, xs = np.where(mask)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
        x0, x1 = max(0, x0 - mx), min(width, x1 + mx)
        y0, y1 = max(0, y0 - my), min(height, y1 + my)
        pixels = rgb.copy()
        if whiten:
            pixels[~mask] = 255
        items.append({"group": group, "image": Image.fromarray(pixels[y0:y1, x0:x1]),
                      "box": (int(x0), int(y0), int(x1), int(y1)), "area": area})
    return sorted(items, key=lambda item: -item["area"])


def allowed_types(group, catalog):
    """Catalogue clothing types for this group that actually exist in the catalogue."""
    present = set(catalog["articleType"].astype(str))
    return [t for t in TYPE_HINTS.get(group, []) if t in present]


def search_outfit(index, detector, image, k=3, text="", gender="Any",
                  restrict_types=True, min_area=0.005):
    """Detect the items in an outfit photo and search for each. Returns [(item, matches), ...]."""
    image = load_image(image)
    items = crops_from_labels(image, detector.label_map(image), detector.labels, min_area=min_area)
    results = []
    for item in items:
        filters = {"gender": gender}
        types = allowed_types(item["group"], index.catalog) if restrict_types else []
        if types:
            filters["articleType"] = types      # a list means "any of these"
        results.append((item, index.search(item["image"], text, image_weight=0.7,
                                           k=k, filters=filters)))
    return results
