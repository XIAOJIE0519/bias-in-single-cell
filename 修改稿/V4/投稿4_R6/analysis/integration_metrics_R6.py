"""Global study-label diagnostics used in the R6 analysis."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def average_silhouette_width(embedding: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    if np.unique(labels).size < 2:
        return float("nan")
    return float(silhouette_score(np.asarray(embedding), labels))


def lisi(embedding: np.ndarray, labels: np.ndarray, n_neighbors: int = 90) -> float:
    """Median Gaussian-weighted inverse-Simpson index of nearby study labels."""
    embedding = np.asarray(embedding)
    labels = np.asarray(labels)
    n_neighbors_with_self = min(n_neighbors + 1, embedding.shape[0])
    nn = NearestNeighbors(n_neighbors=n_neighbors_with_self).fit(embedding)
    distances, indices = nn.kneighbors(embedding)
    distances, indices = distances[:, 1:], indices[:, 1:]
    sigma = np.maximum(np.median(distances, axis=1), 1e-8)
    weights = np.exp(-(distances**2) / (2 * sigma[:, None] ** 2))
    weights /= weights.sum(axis=1, keepdims=True)
    _, encoded = np.unique(labels, return_inverse=True)
    n_labels = int(encoded.max()) + 1
    scores = np.empty(embedding.shape[0], dtype=float)
    for i, (neighbors, row_weights) in enumerate(zip(indices, weights)):
        probabilities = np.bincount(
            encoded[neighbors], weights=row_weights, minlength=n_labels
        )
        scores[i] = 1.0 / np.square(probabilities).sum()
    return float(np.median(scores))
