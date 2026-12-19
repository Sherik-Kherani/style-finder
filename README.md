# Style Finder

Multimodal fashion search: find products from a photo, a text description, or both.
Three CLIP models are compared on measured retrieval quality, and an optional vision LLM
gives styling advice based only on the retrieved items (RAG).

```
photo / text -> CLIP encoder -> cosine search over product vectors -> filters -> matches
                                         matches + photo -> vision LLM -> grounded advice
```

## Results

Evaluated on [5000] products from the `ashraq/fashion-product-images-small` dataset.
P@5 (precision at 5) is the share of the top 5 results that are correct.

| Model | Image→image: type P@5 | Image→image: colour P@5 | Text→image: colour+type P@5 | ms per text search (CPU) |
|---|---|---|---|---|
| CLIP ViT-B/32 | 0.751 | 0.402 | 0.435 | 29.3 |
| CLIP ViT-B/16 | 0.768 | 0.402 | 0.439 | 26.0 |
| FashionCLIP | **0.813** | **0.415** | **0.584** | 38.8 |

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

Run the app (uses FashionCLIP by default):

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

## Design decisions

- **CLIP-style models** place images and text in one vector space, so one index serves
  photo queries and text queries.
- **Score fusion with z-scores.** Image-to-image and text-to-image similarities are on
  different scales, so each is standardised before being mixed.
- **Exact NumPy search.** Simple and fast enough at this size; a vector database is the
  next step for larger catalogues.
- **Padding instead of cropping.** CLIP's default preprocessing centre-crops to a square,
  which can cut off parts of tall clothing photos.

## Limitations

- Dataset images are small thumbnails, which limits fine detail such as prints.
- A full-body photo is compared against single-product images. The top/bottom option is a
  rough workaround; detecting each garment is the proper fix.
- Shop links open searches by product name and do not check stock or price.
- The dataset has no prices, so budget-based features need another data source.

## Roadmap

1. Replace NumPy search with FAISS or Qdrant and benchmark speed
2. Detect each garment in an outfit photo and search them separately
3. Deploy a public demo
4. Add an agent that builds an outfit within a budget