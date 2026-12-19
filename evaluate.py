"""Precision@k, so you can quote measured quality instead of 'it works'."""
import numpy as np

from engine import StyleIndex


def image_precision(index, column, k=5, n=500, seed=0):
    """Query with a catalogue image; how many neighbours share its label?"""
    labels = index.catalog[column].astype(str).to_numpy()
    valid = np.flatnonzero(labels != "")
    if len(valid) == 0 or len(labels) <= k:
        return None
    sample = np.random.default_rng(seed).choice(valid, min(n, len(valid)), replace=False)
    hits = []
    for i in sample:
        scores = index.vectors @ index.vectors[i]
        scores[i] = -np.inf  # never count the query itself
        top = np.argsort(-scores)[:k]
        hits.append(np.mean(labels[top] == labels[i]))
    return float(np.mean(hits))


def text_precision(index, k=5, n=200, seed=0):
    """Query '<colour> <type>'; how many results have both right?"""
    pairs = index.catalog[["baseColour", "articleType"]].astype(str)
    pairs = pairs[(pairs != "").all(axis=1)]
    counts = pairs.value_counts()
    combos = list(counts[counts >= k].index)
    if not combos:
        return None
    picked = np.random.default_rng(seed).permutation(len(combos))[:n]
    hits = []
    for c in picked:
        colour, kind = combos[c]
        found = index.search(text=f"a photo of {colour} {kind}".lower(), k=k)
        hits.append(np.mean((found["baseColour"] == colour) & (found["articleType"] == kind)))
    return float(np.mean(hits))


if __name__ == "__main__":
    import sys
    import time

    model = sys.argv[1] if len(sys.argv) > 1 else "b32"
    idx = StyleIndex.load(model)
    print(f"Model: {model}")
    for col in ("articleType", "baseColour"):
        print(f"image -> image  {col:12s} P@5 = {image_precision(idx, col):.3f}")
    print(f"text  -> image  colour+type  P@5 = {text_precision(idx):.3f}")
    start = time.perf_counter()
    for _ in range(20):
        idx.search(text="blue shirt", k=5)
    print(f"ms per text search = {(time.perf_counter() - start) / 20 * 1000:.1f}")
