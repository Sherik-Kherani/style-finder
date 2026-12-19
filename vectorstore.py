"""Interchangeable vector search back-ends. Each has: search(query_vector, n) -> (ids, scores)."""
import numpy as np


class NumpyStore:
    """Exact search: compare the query with every vector. Simple, but slows down as data grows."""
    name = "numpy"

    def __init__(self, vectors):
        self.vectors = vectors

    def search(self, q, n):
        scores = self.vectors @ q
        n = min(n, len(scores))
        ids = np.argpartition(-scores, n - 1)[:n]      # pick the n best without a full sort
        ids = ids[np.argsort(-scores[ids])]
        return ids, scores[ids]


class FaissStore:
    """FAISS: kind='flat' is exact, kind='hnsw' is approximate but much faster at scale."""

    def __init__(self, vectors, kind="flat", m=32, ef_construction=200, ef_search=64):
        import faiss
        self.name = f"faiss-{kind}"
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        dim = vectors.shape[1]
        if kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = ef_construction
            self.index.hnsw.efSearch = ef_search
        elif kind == "flat":
            self.index = faiss.IndexFlatIP(dim)         # IP = inner product = cosine (vectors are normalised)
        else:
            raise ValueError("kind must be 'flat' or 'hnsw'")
        self.index.add(vectors)

    def search(self, q, n):
        n = min(n, self.index.ntotal)
        scores, ids = self.index.search(np.ascontiguousarray(q, dtype="float32").reshape(1, -1), n)
        keep = ids[0] >= 0                              # approximate search can return -1 for "none"
        return ids[0][keep], scores[0][keep]


def make_store(backend, vectors):
    if backend == "numpy":
        return NumpyStore(vectors)
    if backend == "faiss":
        return FaissStore(vectors, "flat")
    if backend == "faiss-hnsw":
        return FaissStore(vectors, "hnsw")
    raise ValueError(f"Unknown backend: {backend}")
