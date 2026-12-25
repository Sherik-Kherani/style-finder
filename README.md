# Style Finder

Multimodal fashion search: find products from a photo, a text description, or both.
It can also take a full-outfit photo, detect each garment, and search for each one separately.
Three CLIP models are compared on measured retrieval quality, and an optional vision LLM
gives styling advice based only on the retrieved items (RAG).

![Style Finder demo](docs/demo.png)

```
photo / text -> CLIP encoder -> vector index (FAISS) -> candidates -> exact re-scoring + filters -> matches
outfit photo -> clothing segmentation -> one crop per garment -> the same search for each crop
                                          matches + photo -> vision LLM -> grounded advice
```

## Results

### Model comparison

Evaluated on 5,000 and 20,000 products from the `ashraq/fashion-product-images-small`
dataset. P@5 (precision at 5) is the share of the top 5 results that are correct.

| Model | Items | Image→image: type P@5 | Image→image: colour P@5 | Text→image: colour+type P@5 |
|---|---|---|---|---|
| CLIP ViT-B/32 | 5,000 | 0.751 | 0.402 | 0.435 |
| CLIP ViT-B/16 | 5,000 | 0.768 | 0.402 | 0.439 |
| FashionCLIP | 5,000 | **0.813** | **0.415** | **0.584** |
| CLIP ViT-B/32 | 20,000 | 0.808 | 0.418 | 0.329 |
| CLIP ViT-B/16 | 20,000 | 0.805 | 0.395 | 0.347 |
| FashionCLIP | 20,000 | **0.849** | **0.430** | **0.465** |

**Takeaways**
- FashionCLIP is the best model at both catalogue sizes. At 20,000 items it leads
  text-to-image search by about 14 points over B/32 and about 12 over B/16, and leads
  product-type matching by about 4 points.
- B/16 and B/32 perform about the same; the differences are within the noise of this test.
- Text scores are lower at 20,000 items than at 5,000 for every model. The two sizes are not
  directly comparable: the larger catalogue has more near-duplicate products and rarer
  colour-and-type combinations, so the test itself is harder. The model ranking is the same.
- All three models take roughly 25 to 40 ms per text query on a CPU. Timings come from single
  runs and vary between runs, so differences between models are not meaningful.

**How to read these numbers (limits of the evaluation)**
- Scores use the dataset's own labels. They measure whether results match the labelled
  colour and type, not whether an outfit "looks good".
- Colour precision is low for every model (about 0.40 to 0.43). Image-to-image search mostly
  finds items with a similar shape and style, and the colour labels overlap
  (e.g. "Navy Blue" vs "Blue").
- The text score is strict: a result counts only if both colour and type match exactly.
- Queries use items from the same catalogue, with modest sample sizes (500 image queries,
  up to 200 text queries), so treat differences of about 0.02 as inconclusive.

### Search speed

Vector search only (model encoding time is not included). The 20,000 row uses the real
catalogue vectors; larger sizes are real vectors copied with small noise, so treat them as
synthetic. Single run on a laptop CPU.

| Items | NumPy (exact) | FAISS flat (exact) | FAISS HNSW (approx.) | HNSW recall@10 |
|---|---|---|---|---|
| 20,000 (real) | 5.11 ms | 11.36 ms | 0.29 ms | 1.000 |
| 50,000 (synthetic) | 9.82 ms | 24.38 ms | 0.30 ms | 1.000 |
| 200,000 (synthetic) | 30.74 ms | 82.75 ms | 0.83 ms | 0.995 |

- HNSW query time stays under 1 ms while NumPy grows to about 31 ms at 200K items
  (roughly 35x faster).
- At 200K items HNSW's recall dropped to 0.995: it missed about 1 in 200 true neighbours.
- FAISS flat was slower than NumPy for single queries on this machine.
- HNSW is slow to build (124 s at 200K items) and approximate.
- Timings vary between runs. At small sizes the model's encoding time dominates search time.

## Features

- Search by photo, by text, or both, with a slider to balance the two
- Filters for gender, clothing type and colour
- Outfit mode: detects each garment in a full-outfit photo and searches for each separately
- Option to search only the top or bottom half of a photo
- Photos are padded to a square so CLIP does not crop off collars or hems
- Optional AI stylist that recommends only from the retrieved products
- Links to shop searches for the top results
- Fast vector search with FAISS (exact or HNSW approximate), swappable through one setting

## Setup (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python prepare_data.py --limit 20000   # downloads the dataset (about 270 MB)
```

Build an index for each model you want to use (each downloads a model of a few hundred MB
on first use; a GPU, e.g. Google Colab, is much faster):

```bash
python build_index.py b32
python build_index.py b16
python build_index.py fashion
```

Run the app (FashionCLIP model; the search back-end is set by `BACKEND` at the top of
`app.py`: `"numpy"`, `"faiss"` or `"faiss-hnsw"`):

```bash
python app.py
```

Then open the local address printed in the terminal. The **Outfit** tab downloads a
clothing segmentation model (about 100 MB) the first time it is used.

To use your own pictures instead of the public dataset:
`python prepare_data.py --folder my_clothes/`, then rebuild the indexes.

## Evaluate, benchmark and test

```bash
python evaluate.py b32        # or b16, fashion
python benchmark.py fashion 20000 50000 200000   # compare search back-ends
python outfit_report.py my_outfits/              # picture per outfit photo in docs/outfits/
pip install pytest
python -m pytest -q           # logic tests, no model download needed
```

## AI stylist (optional)

Works with any OpenAI-compatible endpoint. For a free local setup with
[Ollama](https://ollama.com): `ollama pull llava`, then

```bash
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=llava
```

On Windows PowerShell use `$env:LLM_BASE_URL="..."`. For a hosted provider, also set
`LLM_API_KEY`. The prompt tells the model to recommend only the retrieved items; this
reduces, but does not eliminate, made-up products.

## Project structure

| File | Purpose |
|---|---|
| `prepare_data.py` | Builds the product catalogue (dataset or your own folder) |
| `build_index.py` | Embeds every product image and saves the vectors |
| `engine.py` | Encoder, image padding and the search function |
| `vectorstore.py` | Interchangeable search back-ends: NumPy, FAISS flat, FAISS HNSW |
| `garments.py` | Clothing segmentation, one crop per garment, per-item search |
| `stylist.py` | Optional RAG step with a vision LLM |
| `app.py` | Gradio web interface (Search tab and Outfit tab) |
| `evaluate.py` | Precision@5 and search timing |
| `benchmark.py` | Compares search back-ends on speed and recall |
| `outfit_report.py` | Saves a picture per outfit photo: detected items and their matches |
| `tests/test_engine.py` | Tests using a fake encoder and a fake detector |

## Design decisions

- **CLIP-style models** place images and text in one vector space, so one index serves
  photo queries and text queries.
- **Score fusion with z-scores.** Image-to-image and text-to-image similarities are on
  different scales, so each is standardised before being mixed.
- **Two-stage search.** A vector index (FAISS) finds the best candidates quickly, then only
  those candidates are scored exactly and mixed. Filters are applied afterwards, and the
  search widens automatically if too few candidates pass.
- **Swappable back-ends.** `StyleIndex.load("fashion", backend="numpy" | "faiss" | "faiss-hnsw")`.
- **Padding instead of cropping.** CLIP's default preprocessing centre-crops to a square,
  which can cut off parts of tall clothing photos.
- **Segmentation instead of box detection.** A SegFormer model labels every pixel, so each
  garment crop contains only that item, with the background painted white like a catalogue photo.
- **Type restriction in outfit mode.** Each detected item is only matched against clothing
  types that make sense for it (shoes against shoes, and so on).
- **Fix A:** the outfit report excludes kids' products (gender filter Men, Women, Unisex).
- **Fix B:** small items (shoes, belts, sunglasses, hats) use a lower size cutoff, because
  they take up little of the photo.

## Limitations

- Dataset images are small thumbnails, which limits fine detail such as prints.
- Outfit mode works best on clear, full-body, front-facing photos. It struggles with seated
  poses, crossed arms, crowded scenes and heavy cropping.
- "Upper-clothes" also covers jackets and coats, so layers can merge into one item.
- Small items such as shoes and belts are sometimes missed.
- A stray mislabelled pixel can enlarge a crop box.
- Colour matching is weak: image similarity favours shape and style over colour.
- The same popular products can appear in many results, especially with a small catalogue.
- Shop links open searches by product name and do not check stock or price.
- The dataset has no prices, so budget-based features need another data source.
- Scale benchmarks above 20,000 items are synthetic (real vectors plus noise).
- HNSW is approximate: it can miss some true neighbours, and takes longer to build.
- Filters are applied after the vector search, not inside it. A database with built-in
  filtering (such as Qdrant) would handle very strict filters better.

## Roadmap

1. Estimate each item's dominant colour from its crop and use it in the search
2. Deploy a public demo
3. Add an agent that builds an outfit within a budget
4. Try Qdrant for filtering inside the search
5. Try a larger segmentation model

## Credits

- Dataset: `ashraq/fashion-product-images-small` on Hugging Face (check its page for the
  licence before publishing).
- Models: OpenAI CLIP (`openai/clip-vit-base-patch32`, `openai/clip-vit-base-patch16`),
  FashionCLIP (`patrickjohncyh/fashion-clip`) and the SegFormer clothes model
  (`mattmdjaga/segformer_b2_clothes`, licence listed as "other", linking to NVIDIA's
  SegFormer licence; check it before any commercial use), loaded through Hugging Face
  Transformers.
- Libraries: FAISS, Gradio, PyTorch.