# Style Finder

![Style Finder demo](docs/demo.png)

Multimodal fashion search: find products from a photo, a text description, or both.
Three CLIP models are compared on measured retrieval quality, and an optional vision LLM
gives styling advice based only on the retrieved items (RAG).

```
photo / text -> CLIP encoder -> vector index (FAISS) -> candidates -> exact re-scoring + filters -> matches
                                          matches + photo -> vision LLM -> grounded advice
```

## Results

Evaluated on [5,000] products from the `ashraq/fashion-product-images-small` dataset.
P@5 (precision at 5) is the share of the top 5 results that are correct.

| Model | Image→image: type P@5 | Image→image: colour P@5 | Text→image: colour+type P@5 | ms per text search (CPU) |
|---|---|---|---|---|
| CLIP ViT-B/32 | 0.751 | 0.402 | 0.435 | 29.3 |
| CLIP ViT-B/16 | 0.768 | 0.402 | 0.439 | 26.0 |
| FashionCLIP | **0.813** | **0.415** | **0.584** | 38.8 |

### Search speed (synthetic scale test)

Vector search only (the model's encoding time is not included). Sizes above the real
catalogue are real vectors copied with small noise, so treat them as synthetic.

| Items | NumPy (exact) | FAISS flat (exact) | FAISS HNSW (approx.) | HNSW recall@10 |
|---|---|---|---|---|
| 5,000 | 0.87 ms | 1.18 ms | 0.23 ms | 1.00 |
| 50,000 | 8.68 ms | 22.17 ms | 0.24 ms | 1.00 |
| 200,000 | 33.37 ms | 89.87 ms | 0.25 ms | 1.00 |

- HNSW query time stays near 0.25 ms as the data grows, about 130x faster than NumPy at 200K items.
- FAISS flat was not faster than NumPy on my machine for single queries.
- HNSW is slower to build (73 s at 200K items) and approximate. Recall of 1.00 comes
  from easy synthetic data and may be lower on real, varied queries.
- At 5,000 items the model's encoding time dominates, so users will not notice the speedup.
  It matters for larger catalogues.

**Takeaways**
- FashionCLIP is the best model. It raises text-to-image precision from 0.435 to 0.584
  and product-type matching from 0.751 to 0.813, at roughly 10 ms extra per search.
- B/16 and B/32 perform about the same; the differences are within the noise of this test.
- Timings come from a single run on a CPU, so small differences (such as B/32 vs B/16)
  are not meaningful.

**How to read these numbers (limits of the evaluation)**
- Scores use the dataset's own labels. They measure whether results match the labelled
  colour and type, not whether an outfit "looks good".
- Colour precision is low for every model (about 0.40). Image-to-image search mostly finds
  items with a similar shape and style, and the colour labels overlap
  (e.g. "Navy Blue" vs "Blue").
- The text score is strict: a result counts only if both colour and type match exactly.
- Queries use items from the same catalogue, and the sample sizes are modest (500 image
  queries, up to 200 text queries), so treat differences of about 0.02 as inconclusive.

## Features

- Search by photo, by text, or both, with a slider to balance the two
- Filters for gender, clothing type and colour
- Option to search only the top or bottom half of an outfit photo
- Photos are padded to a square so CLIP does not crop off collars or hems
- Optional AI stylist that recommends only from the retrieved products
- Links to shop searches for the top results
- Fast vector search with FAISS (exact or HNSW approximate), swappable through one setting

## Setup (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python prepare_data.py --limit 5000   # downloads the dataset (about 270 MB)
```

Build an index for each model you want to use (each downloads a model of a few
hundred MB on first use; a GPU, e.g. Google Colab, is much faster):

```bash
python build_index.py b32
python build_index.py b16
python build_index.py fashion
```

Run the app (FashionCLIP model, FAISS HNSW search by default):

```bash
python app.py
```

Then open the local address printed in the terminal.

To use your own pictures instead of the public dataset:
`python prepare_data.py --folder my_clothes/`, then rebuild the indexes.

## Evaluate and test

```bash
python evaluate.py b32        # or b16, fashion
pip install pytest
python -m pytest -q           # logic tests, no model download needed
python benchmark.py fashion 5000 50000 200000   # compare search back-ends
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
| `stylist.py` | Optional RAG step with a vision LLM |
| `app.py` | Gradio web interface |
| `evaluate.py` | Precision@5 and search timing |
| `tests/test_engine.py` | Tests using a fake encoder |
| `vectorstore.py` | Interchangeable search back-ends: NumPy, FAISS flat, FAISS HNSW |
| `benchmark.py` | Compares back-ends on speed and recall |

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

## Limitations

- Dataset images are small thumbnails, which limits fine detail such as prints.
- A full-body photo is compared against single-product images. The top/bottom option is a
  rough workaround; detecting each garment is the proper fix.
- Shop links open searches by product name and do not check stock or price.
- The dataset has no prices, so budget-based features need another data source.
- Scale benchmarks are synthetic (real vectors plus noise), not a real large catalogue.
- HNSW is approximate: it can miss some true neighbours, and takes longer to build.
- Filters are applied after the vector search, not inside it. A database with built-in
  filtering (such as Qdrant) would handle very strict filters better.

## Roadmap

1. Detect each garment in an outfit photo and search them separately
2. Deploy a public demo
3. Add an agent that builds an outfit within a budget
4. Try Qdrant for filtering inside the search

## Credits

- Dataset: `ashraq/fashion-product-images-small` on Hugging Face.
- Models: OpenAI CLIP (`openai/clip-vit-base-patch32`, `openai/clip-vit-base-patch16`) and FashionCLIP (`patrickjohncyh/fashion-clip`), loaded through Hugging Face Transformers.
- Libraries: FAISS, Gradio, PyTorch.