"""
Resume-to-Job Ranking Module.

This module provides ranking utilities to:
- Score and rank a list of job postings for a given candidate resume.
- Generate the resume embedding once and batch-encode job descriptions.
- Use 1-to-N cosine similarity for vectorized ranking.
- Return sorted results from highest to lowest similarity with optional top-k truncation.

Dependencies:
- ai.matching.embeddings
- ai.matching.similarity
- ai.matching.matcher
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np

from ai.matching.embeddings import generate_embedding, generate_embeddings, load_embedding_model
from ai.matching.matcher import build_job_text, build_resume_text
from ai.matching.similarity import compute_1_to_n_similarity


def rank_jobs_by_embeddings(
    resume_embedding: np.ndarray,
    job_embeddings: np.ndarray,
    jobs: List[Dict[str, Any]],
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Rank job records against a precomputed resume embedding using candidate job embeddings.

    Args:
        resume_embedding: 1D array of shape (D,) representing the candidate's resume embedding.
        job_embeddings: 2D array of shape (N, D) representing job embeddings.
        jobs: List of N job record dictionaries corresponding to `job_embeddings`.
        top_k: Optional maximum number of top-ranked results to return.

    Returns:
        List[Dict[str, Any]]: Ranked list of dictionaries with job_id, job_title,
            similarity_score, and rank, sorted from highest to lowest similarity.
    """
    if not jobs or job_embeddings.size == 0:
        return []

    if top_k is not None and top_k <= 0:
        return []

    if len(jobs) != job_embeddings.shape[0]:
        raise ValueError(
            f"Length mismatch: {len(jobs)} job records vs {job_embeddings.shape[0]} embeddings"
        )

    # Compute 1-to-N cosine similarity
    scores = compute_1_to_n_similarity(resume_embedding, job_embeddings)

    # Pair each job with its similarity score
    ranked: List[Dict[str, Any]] = []
    for idx, (job, score) in enumerate(zip(jobs, scores)):
        ranked.append(
            {
                "job_id": job.get("job_id"),
                "job_title": job.get("job_title"),
                "similarity_score": round(float(score), 4),
                "_original_index": idx,
            }
        )

    # Sort descending by similarity score
    ranked.sort(key=lambda item: item["similarity_score"], reverse=True)

    # Apply top_k truncation if requested
    if top_k is not None:
        ranked = ranked[:top_k]

    # Add 1-based rank position and remove internal helper fields
    for rank_idx, item in enumerate(ranked, start=1):
        item["rank"] = rank_idx
        item.pop("_original_index", None)

    return ranked


def rank_jobs_for_resume(
    resume: Dict[str, Any],
    jobs: List[Dict[str, Any]],
    top_k: Optional[int] = None,
    batch_size: int = 32,
    model: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Rank a list of job postings for a given candidate resume.

    This function:
    1. Generates the resume embedding ONCE.
    2. Builds formatted text for all jobs and encodes them in batches.
    3. Computes 1-to-N cosine similarity.
    4. Returns ranked results sorted by similarity score descending.

    Args:
        resume: Structured resume dictionary.
        jobs: List of parsed job dictionaries.
        top_k: Optional number of top results to return. If None, returns all jobs.
        batch_size: Batch size for encoding job texts. Defaults to 32.
        model: Optional pre-loaded SentenceTransformer model instance or model identifier.

    Returns:
        List[Dict[str, Any]]: Sorted list of match result dictionaries containing
            `job_id`, `job_title`, `similarity_score`, and `rank`.
            Returns an empty list if `jobs` is empty.
    """
    if not jobs:
        return []

    if top_k is not None and top_k <= 0:
        return []

    # 1. Generate the resume embedding ONCE
    resume_text = build_resume_text(resume)
    resume_embedding = generate_embedding(resume_text, model=model, normalize=True)

    # 2. Convert all jobs to matching text and batch-generate embeddings
    job_texts = [build_job_text(job) for job in jobs]
    job_embeddings = generate_embeddings(
        job_texts,
        model=model,
        batch_size=batch_size,
        normalize=True,
        show_progress_bar=False,
    )

    # 3. Compute similarities and rank
    return rank_jobs_by_embeddings(
        resume_embedding=resume_embedding,
        job_embeddings=job_embeddings,
        jobs=jobs,
        top_k=top_k,
    )
