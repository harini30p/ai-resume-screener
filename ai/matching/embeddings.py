"""
SBERT Embedding Generation Module for Resume and Job Description Matching.

This module provides reusable utilities to:
- Load and cache the Sentence-BERT (SBERT) model.
- Generate dense vector embeddings for individual text strings.
- Generate dense vector embeddings in batches for lists of texts.

Model: sentence-transformers/all-MiniLM-L6-v2
Output Dimension: 384
"""

from typing import Dict, List, Optional, Union
import logging
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

# Global in-memory cache to avoid re-initializing or re-loading weights repeatedly
_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


def load_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: Optional[str] = None,
) -> SentenceTransformer:
    """
    Load and cache a SentenceTransformer embedding model.

    If the model has already been loaded with the specified `model_name` and `device`,
    the cached instance is returned to eliminate redundant loading and memory overhead.

    Args:
        model_name: HuggingFace model identifier or local directory path.
            Defaults to 'sentence-transformers/all-MiniLM-L6-v2'.
        device: Device to load the model on ('cpu', 'cuda', etc.). If None,
            SentenceTransformer automatically detects the best available hardware.

    Returns:
        SentenceTransformer: The loaded and cached SentenceTransformer instance.
    """
    cache_key = f"{model_name}_{device}"
    if cache_key in _MODEL_CACHE:
        logger.debug("Returning cached SBERT model for key: %s", cache_key)
        return _MODEL_CACHE[cache_key]

    logger.info("Loading SBERT model: %s (device: %s)", model_name, device)
    model = SentenceTransformer(model_name, device=device)
    _MODEL_CACHE[cache_key] = model
    return model


def generate_embedding(
    text: str,
    model: Optional[Union[SentenceTransformer, str]] = None,
    normalize: bool = True,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Generate an embedding vector for a single text string.

    Args:
        text: Input string to embed.
        model: Optional pre-loaded SentenceTransformer instance, or model name string.
            If None, uses the default cached model ('sentence-transformers/all-MiniLM-L6-v2').
        normalize: If True, normalizes embeddings to unit length (L2 norm = 1.0).
            Recommended for cosine similarity. Defaults to True.
        device: Device to run inference on ('cpu', 'cuda', etc.). Used if model needs loading.

    Returns:
        np.ndarray: 1D numpy array representing the text embedding (float32).
    """
    if isinstance(model, SentenceTransformer):
        sbert_model = model
    elif isinstance(model, str):
        sbert_model = load_embedding_model(model_name=model, device=device)
    else:
        sbert_model = load_embedding_model(model_name=DEFAULT_MODEL_NAME, device=device)

    embedding = sbert_model.encode(
        text,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )

    return np.asarray(embedding, dtype=np.float32)


def generate_embeddings(
    texts: List[str],
    model: Optional[Union[SentenceTransformer, str]] = None,
    batch_size: int = 32,
    normalize: bool = True,
    show_progress_bar: bool = False,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Generate embeddings for a list of text strings in batches.

    Args:
        texts: List of text strings to embed.
        model: Optional pre-loaded SentenceTransformer instance, or model name string.
            If None, uses the default cached model ('sentence-transformers/all-MiniLM-L6-v2').
        batch_size: Number of texts processed per batch. Defaults to 32.
        normalize: If True, normalizes embeddings to unit length (L2 norm = 1.0).
            Recommended for cosine similarity. Defaults to True.
        show_progress_bar: Whether to display a progress bar during encoding. Defaults to False.
        device: Device to run inference on ('cpu', 'cuda', etc.). Used if model needs loading.

    Returns:
        np.ndarray: 2D numpy array of shape (len(texts), embedding_dim) (float32).
            Returns an empty 2D array of shape (0, embedding_dim) if `texts` is empty.
    """
    if isinstance(model, SentenceTransformer):
        sbert_model = model
    elif isinstance(model, str):
        sbert_model = load_embedding_model(model_name=model, device=device)
    else:
        sbert_model = load_embedding_model(model_name=DEFAULT_MODEL_NAME, device=device)

    if not texts:
        if hasattr(sbert_model, "get_embedding_dimension"):
            dim = sbert_model.get_embedding_dimension() or 384
        elif hasattr(sbert_model, "get_sentence_embedding_dimension"):
            dim = sbert_model.get_sentence_embedding_dimension() or 384
        else:
            dim = 384
        return np.empty((0, dim), dtype=np.float32)

    embeddings = sbert_model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=show_progress_bar,
    )

    return np.asarray(embeddings, dtype=np.float32)
