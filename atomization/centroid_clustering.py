"""Optional centroid-based clustering backends for idea-atom experiments."""

import math

import numpy as np


def cluster_centroids(
    embeddings: np.ndarray,
    method: str,
    n_clusters: int | None,
    *,
    epochs: float = 5,
    seed: int = 42,
) -> np.ndarray:
    """Return nearest-centroid labels in input order using normalized BGE vectors.

    Both methods optimize squared Euclidean distance on the same normalized
    input. Neither has a noise class. FAISS is imported only for e-means.
    """
    x = np.ascontiguousarray(embeddings, dtype=np.float32)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError("embeddings must be a nonempty two-dimensional matrix")
    if not np.isfinite(x).all():
        raise ValueError("embeddings must be finite")
    if n_clusters is None or not 1 <= n_clusters <= len(x):
        raise ValueError("n_clusters must be between 1 and the number of embeddings")
    if not isinstance(n_clusters, (int, np.integer)):
        raise ValueError("n_clusters must be an integer")
    if method not in {"emeans", "kmeans"}:
        raise ValueError(f"Unknown centroid method: {method}")
    if method == "emeans" and (not math.isfinite(epochs) or epochs <= 0):
        raise ValueError("emeans epochs must be finite and positive")

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(norms).all():
        raise ValueError("embeddings must have finite nonzero norms")
    x = np.ascontiguousarray(x / norms)
    print(f"Clustering with {method} (k={n_clusters}, seed={seed})...")

    if n_clusters == 1:
        return np.zeros(len(x), dtype=np.intp)
    if method == "emeans":
        try:
            from faiss.contrib.e_means import NumpyEmeans
        except ImportError as exc:
            raise ImportError(
                "e-means requires FAISS with NumpyEmeans; "
                "install it with: pip install 'faiss-cpu>=1.16.1'"
            ) from exc

        model = NumpyEmeans(x.shape[1], n_clusters, nepochs=epochs, seed=seed)
        model.train(x)
        # Training labels may correspond to centroids before the last update.
        # Reassign exactly once to obtain labels against the final centroids.
        _, labels = model.assign(x)
    else:
        from sklearn.cluster import KMeans

        labels = KMeans(
            n_clusters=n_clusters, n_init=1, random_state=seed, algorithm="lloyd"
        ).fit_predict(x)

    labels = np.asarray(labels, dtype=np.intp).reshape(-1)
    if labels.shape != (len(x),) or (labels < 0).any() or (labels >= n_clusters).any():
        raise RuntimeError(f"{method} returned invalid cluster assignments")
    return labels
