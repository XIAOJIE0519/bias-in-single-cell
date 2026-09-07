"""Metric definitions used by the archived five-study global diagnostic register.

The functions return untransformed quantities with the directions reported in
the manuscript: study-label ASW closer to zero indicates weaker separation,
cell-type ASW higher indicates stronger separation, iLISI higher indicates more
study-label diversity, cLISI lower indicates less cross-cell-type mixing, and
graph connectivity higher indicates greater within-type continuity. Explicit
cell IDs must accompany every representation passed to
:func:`evaluate_representations`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def average_silhouette_width(embedding: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    if np.unique(labels).size < 2:
        return float("nan")
    return float(silhouette_score(np.asarray(embedding), labels))


def lisi(embedding: np.ndarray, labels: np.ndarray, n_neighbors: int = 90) -> float:
    """Median Gaussian-weighted inverse-Simpson index in local neighbours."""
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
    for i, (neighbours, row_weights) in enumerate(zip(indices, weights)):
        probabilities = np.bincount(
            encoded[neighbours], weights=row_weights, minlength=n_labels
        )
        scores[i] = 1.0 / np.square(probabilities).sum()
    return float(np.median(scores))


def graph_connectivity(
    embedding: np.ndarray, celltype_labels: np.ndarray, n_neighbors: int = 15
) -> float:
    """Mean largest-component fraction in cell-type-specific kNN graphs."""
    embedding = np.asarray(embedding)
    celltype_labels = np.asarray(celltype_labels)
    scores: list[float] = []
    for label in np.unique(celltype_labels):
        mask = celltype_labels == label
        n_cells = int(mask.sum())
        if n_cells < 2:
            continue
        k = min(n_neighbors + 1, n_cells)
        indices = NearestNeighbors(n_neighbors=k).fit(embedding[mask]).kneighbors(
            return_distance=False
        )
        rows = np.repeat(np.arange(n_cells), k - 1)
        cols = indices[:, 1:].reshape(-1)
        graph = csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n_cells, n_cells))
        graph = graph.maximum(graph.T)
        _, components = connected_components(graph, directed=False)
        largest = np.bincount(components).max()
        scores.append(float(largest / n_cells))
    return float(np.mean(scores)) if scores else float("nan")


def evaluate_representations(
    representations: dict[str, np.ndarray],
    representation_cell_ids: dict[str, np.ndarray],
    manifest_cell_ids: np.ndarray,
    study_labels: np.ndarray,
    celltype_labels: np.ndarray,
    *,
    lisi_neighbors: int = 90,
    n_neighbors: int = 15,
) -> pd.DataFrame:
    manifest_cell_ids = np.asarray(manifest_cell_ids).astype(str)
    n_cells = len(manifest_cell_ids)
    if len(np.unique(manifest_cell_ids)) != n_cells:
        raise ValueError("The cell manifest contains duplicate IDs")
    if len(study_labels) != n_cells or len(celltype_labels) != n_cells:
        raise ValueError("Labels must follow the exact cell manifest")
    if set(representation_cell_ids) != set(representations):
        raise ValueError("Every representation must have an accompanying cell-ID array")
    if any(np.asarray(value).shape[0] != n_cells for value in representations.values()):
        raise ValueError("Every representation must have the manifest row count")
    rows = []
    for method, embedding in representations.items():
        embedding = np.asarray(embedding)
        observed_ids = np.asarray(representation_cell_ids[method]).astype(str)
        if not np.array_equal(observed_ids, manifest_cell_ids):
            raise ValueError(f"Cell identity or order mismatch for {method}")
        rows.append(
            {
                "method": method,
                "batch_ASW": average_silhouette_width(embedding, study_labels),
                "iLISI": lisi(embedding, study_labels, lisi_neighbors),
                "celltype_ASW": average_silhouette_width(embedding, celltype_labels),
                "cLISI": lisi(embedding, celltype_labels, lisi_neighbors),
                "graph_connectivity": graph_connectivity(
                    embedding, celltype_labels, n_neighbors
                ),
                "n_cells": n_cells,
                "n_dims": embedding.shape[1],
                "n_studies": int(np.unique(study_labels).size),
            }
        )
    return pd.DataFrame(rows)
