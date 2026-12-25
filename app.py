"""Gradio UI. Run: python app.py"""
from urllib.parse import quote_plus

import gradio as gr

from engine import DATA, FILTERS, StyleIndex, crop_region, load_image
from garments import GarmentDetector, search_outfit
from stylist import advise

MODEL = "fashion"
BACKEND = "faiss"      # "numpy", "faiss" (exact) or "faiss-hnsw" (approximate, fastest at scale)


def shop_links(matches):
    lines = ["### Find it online"]
    for n, name in enumerate(matches["productDisplayName"].head(5), 1):
        q = quote_plus(str(name))
        lines.append(f"{n}. {name}: [Amazon](https://www.amazon.in/s?k={q}) · "
                     f"[Google Shopping](https://www.google.com/search?tbm=shop&q={q})")
    return "\n".join(lines)


def make_app(index, detector=None):
    holder = {"detector": detector}          # the detector loads on first use (it is a big download)

    def get_detector():
        if holder["detector"] is None:
            holder["detector"] = GarmentDetector()
        return holder["detector"]

    def run(image, text, region, weight, k, use_ai, *chosen):
        if image is None and not (text or "").strip():
            raise gr.Error("Upload a photo, type a description, or both.")
        if image is not None:
            image = crop_region(load_image(image), region)
        matches = index.search(image, text, weight, int(k), dict(zip(FILTERS, chosen)))
        if matches.empty:
            return [], "No items match those filters.", ""
        gallery = [(str(DATA / r.image), f"{n}. {r.productDisplayName}")
                   for n, r in enumerate(matches.itertuples(), 1)]
        advice = advise(text, matches, image) if use_ai else ""
        return gallery, shop_links(matches), advice

    def run_outfit(image, gender, per_item, restrict):
        if image is None:
            raise gr.Error("Upload an outfit photo first.")
        results = search_outfit(index, get_detector(), image, k=int(per_item),
                                gender=gender, restrict_types=restrict)
        if not results:
            return [], [], "No clothing items found. Try a clearer, full-body photo."
        found = [(item["image"], item["group"]) for item, _ in results]
        matches = [(str(DATA / r.image), f"{item['group']}: {r.productDisplayName}")
                   for item, found_items in results for r in found_items.itertuples()]
        names = ", ".join(item["group"] for item, _ in results)
        return found, matches, f"Found {len(results)} item(s): {names}"

    def options(column):
        values = index.catalog[column].astype(str) if column in index.catalog else []
        return ["Any"] + sorted({v for v in values if v})

    with gr.Blocks(title="Style Finder") as demo:
        gr.Markdown("# Style Finder")
        with gr.Tab("Search"):
            gr.Markdown("Search by photo, by words, or both.")
            with gr.Row():
                with gr.Column(scale=1):
                    image = gr.Image(type="pil", label="Outfit or item photo")
                    text = gr.Textbox(label="Description", placeholder="navy blue casual shirt")
                    region = gr.Radio(["Whole photo", "Top half", "Bottom half"],
                                      value="Whole photo", label="Search which part?")
                    weight = gr.Slider(0, 1, 0.6, step=0.05,
                                       label="Photo vs words (used when both are given)")
                    k = gr.Slider(4, 20, 8, step=1, label="Results")
                    chosen = [gr.Dropdown(options(c), value="Any", label=c) for c in FILTERS]
                    use_ai = gr.Checkbox(label="Ask the AI stylist")
                    button = gr.Button("Find my style", variant="primary")
                with gr.Column(scale=2):
                    gallery = gr.Gallery(label="Matches", columns=4, height="auto")
                    advice = gr.Markdown()
                    links = gr.Markdown()
            button.click(run, [image, text, region, weight, k, use_ai, *chosen],
                         [gallery, links, advice])

        with gr.Tab("Outfit (item by item)"):
            gr.Markdown("Upload a full-outfit photo. Each item is detected and searched separately.")
            with gr.Row():
                with gr.Column(scale=1):
                    o_image = gr.Image(type="pil", label="Outfit photo")
                    o_gender = gr.Dropdown(options("gender"), value="Any", label="gender")
                    o_k = gr.Slider(1, 6, 3, step=1, label="Matches per item")
                    o_restrict = gr.Checkbox(value=True, label="Only match sensible clothing types")
                    o_button = gr.Button("Find each item", variant="primary")
                with gr.Column(scale=2):
                    o_status = gr.Markdown()
                    o_found = gr.Gallery(label="Items detected", columns=5, height="auto")
                    o_matches = gr.Gallery(label="Matches per item", columns=4, height="auto")
            o_button.click(run_outfit, [o_image, o_gender, o_k, o_restrict],
                           [o_found, o_matches, o_status])
    return demo


if __name__ == "__main__":
    make_app(StyleIndex.load(MODEL, backend="faiss-hnsw")).launch(allowed_paths=[str(DATA)])
