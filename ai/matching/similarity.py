"""
Cosine Similarity Utilities for Embedding-Based Matching.

This module provides reusable functions to compute cosine similarity:
- Between two individual 1D embedding vectors.
- Between a single 1D query vector and a matrix of candidate embeddings (1-to-N).
- Between two matrices of embeddings (N-to-M pairwise similarity matrix).

Designed to work seamlessly with dense embeddings produced by
`ai.matching.embeddings`.
"""

from typing import Union
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def compute_cosine_similarity(
    vec1: np.ndarray,
    vec2: np.ndarray,
    eps: float = 1e-9,
) -> float:
    """
    Compute cosine similarity between two 1D vectors.

    Args:
        vec1: First vector, 1D array of shape (D,).
        vec2: Second vector, 1D array of shape (D,).
        eps: Small epsilon to prevent division by zero. Defaults to 1e-9.

    Returns:
        float: Cosine similarity score between -1.0 and 1.0.

    Raises:
        ValueError: If vectors do not have matching dimensions or are not 1D/convertible to 1D.
    """
    v1 = np.asarray(vec1, dtype=np.float32).ravel()
    v2 = np.asarray(vec2, dtype=np.float32).ravel()

    if v1.shape != v2.shape:
        raise ValueError(
            f"Vector shapes do not match: {v1.shape} vs {v2.shape}"
        )

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 < eps or norm2 < eps:
        return 0.0

    score = float(np.dot(v1, v2) / (norm1 * norm2))
    return max(-1.0, min(1.0, score))


def compute_1_to_n_similarity(
    query_vector: np.ndarray,
    candidate_vectors: np.ndarray,
) -> np.ndarray:
    """
    Compute cosine similarity between a single query vector and N candidate vectors.

    Args:
        query_vector: Query vector of shape (D,) or (1, D).
        candidate_vectors: Matrix of candidate vectors of shape (N, D).

    Returns:
        np.ndarray: 1D array of shape (N,) containing similarity scores in range [-1.0, 1.0].
            Returns an empty array of shape (0,) if `candidate_vectors` is empty.

    Raises:
        ValueError: If embedding dimensions D do not match.
    """
    q = np.asarray(query_vector, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    elif q.ndim != 2 or q.shape[0] != 1:
        raise ValueError(f"query_vector must have shape (D,) or (1, D), got {q.shape}")

    c = np.asarray(candidate_vectors, dtype=np.float32)
    if c.size == 0:
        return np.empty((0,), dtype=np.float32)

    if c.ndim == 1:
        c = c.reshape(1, -1)
    elif c.ndim != 2:
        raise ValueError(f"candidate_vectors must be 2D of shape (N, D), got {c.shape}")

    if q.shape[1] != c.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: query dimension {q.shape[1]} != candidate dimension {c.shape[1]}"
        )

    scores = cosine_similarity(q, c)[0]
    return np.clip(scores, -1.0, 1.0).astype(np.float32)


def compute_similarity_matrix(
    embeddings_a: np.ndarray,
    embeddings_b: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise cosine similarity matrix between two sets of embeddings.

    Args:
        embeddings_a: 2D array of shape (N, D) representing the first set of vectors.
        embeddings_b: 2D array of shape (M, D) representing the second set of vectors.

    Returns:
        np.ndarray: 2D array of shape (N, M) containing pairwise cosine similarities.
            Returns an empty 2D array if either input is empty.

    Raises:
        ValueError: If embedding dimensions D do not match or arrays are not 2D.
    """
    a = np.asarray(embeddings_a, dtype=np.float32)
    b = np.asarray(embeddings_b, dtype=np.float32)

    if a.size == 0 or b.size == 0:
        return np.empty(
            (a.shape[0] if a.ndim == 2 else 0, b.shape[0] if b.ndim == 2 else 0),
            dtype=np.float32,
        )

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"Both embeddings must be 2D arrays, got shape {a.shape} and {b.shape}"
        )

    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: {a.shape[1]} vs {b.shape[1]}"
        )

    matrix = cosine_similarity(a, b)
    return np.clip(matrix, -1.0, 1.0).astype(np.float32)
