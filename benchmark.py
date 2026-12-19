"""Compare vector search back-ends. Usage: python benchmark.py [model] [sizes...]
Example: python benchmark.py fashion 5000 50000 200000

Sizes above your real catalogue are SYNTHETIC: copies of your real vectors plus small noise.
Report them as synthetic scale tests.
"""
import sys
import time

import numpy as np

from engine import DATA, normalize
from vectorstore import FaissStore, NumpyStore


def grow(real, n, rng):
    """Scale the data up by copying random real vectors and adding a little noise."""
    if n <= len(real):
        return real[:n]
    extra = real[rng.integers(0, len(real), n - len(real))]
    extra = normalize(extra + 0.01 * rng.standard_normal(extra.shape).astype("float32"))
    return np.vstack([real, extra])


def timed_queries(store, queries, n):
    store.search(queries[0], n)  # warm-up
    start = time.perf_counter()
    for q in queries:
        store.search(q, n)
    return (time.perf_counter() - start) / len(queries) * 1000


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "b32"
    sizes = [int(x) for x in sys.argv[2:]] or [5000, 50000, 200000]
    real = np.load(DATA / f"vectors_{model}.npy").astype("float32")
    rng = np.random.default_rng(0)
    K = 10

    print(f"{'items':>8} {'backend':<12} {'build s':>8} {'ms/query':>9} {'recall@10':>10}")
    for size in sizes:
        vectors = grow(real, size, rng)
        queries = normalize(vectors[rng.choice(size, 200, replace=False)]
                            + 0.01 * rng.standard_normal((200, vectors.shape[1])).astype("float32"))
        exact = NumpyStore(vectors)
        truth = [set(exact.search(q, K)[0]) for q in queries]
        for label, make in [("numpy", lambda: NumpyStore(vectors)),
                            ("faiss-flat", lambda: FaissStore(vectors, "flat")),
                            ("faiss-hnsw", lambda: FaissStore(vectors, "hnsw"))]:
            t = time.perf_counter()
            store = make()
            build = time.perf_counter() - t
            ms = timed_queries(store, queries, K)
            recall = np.mean([len(truth[i] & set(store.search(q, K)[0])) / K
                              for i, q in enumerate(queries)])
            print(f"{size:>8} {label:<12} {build:>8.2f} {ms:>9.2f} {recall:>10.3f}")
