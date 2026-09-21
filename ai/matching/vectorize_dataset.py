"""
Dataset Feature Vectorization & Parquet Caching Module for M2 ML Training (High-Performance Batch Version).

This module processes the HuggingFace dataset `med2425/resume-job-fit-merged-v1`
through `ai.parsing.raw_text_adapter` and `ai.matching.feature_engineering`,
extracting the 20 numerical features and caching the dataset splits into:
- `data/processed/train_features.parquet`
- `data/processed/test_features.parquet`

Key Optimization:
- Bulk Batched SBERT Encoding: Encodes resume and job texts in batches of 256 using PyTorch vectorization.
- Vectorized Cosine Similarity: Computes semantic similarities across all pairs via array dot products.
- Immediate Console Flushing (`flush=True`) for background task tracking.
- Strict data-quality assertions (0 NaN/Inf, strict numeric types, preserved 20 feature order).
"""

import math
import os
import sys
import time
from typing import Dict, List, Tuple

import datasets
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ai.matching.embeddings import load_embedding_model
from ai.matching.matcher import build_job_text, build_resume_text
from ai.parsing.raw_text_adapter import (
    parse_raw_jd,
    parse_raw_resume,
)

# Exact 20 feature keys in preserved order
FEATURE_KEYS = [
    "skill_match_score",
    "matched_skill_count",
    "missing_skill_count",
    "candidate_skill_count",
    "required_skill_count",
    "skill_jaccard_similarity",
    "skill_coverage_ratio",
    "semantic_similarity_overall",
    "experience_entry_count",
    "seniority_level_score",
    "seniority_alignment",
    "title_keyword_overlap",
    "experience_tech_overlap_count",
    "education_level_score",
    "education_entry_count",
    "has_stem_degree",
    "project_count",
    "project_tech_overlap_count",
    "has_certifications",
    "has_summary",
]

# Output parquet file locations
TRAIN_PARQUET_PATH = "data/processed/train_features.parquet"
TEST_PARQUET_PATH = "data/processed/test_features.parquet"


def vectorize_split_batched(
    split_dataset: datasets.Dataset,
    split_name: str,
    model: any,
    sbert_batch_size: int = 256,
) -> Tuple[pd.DataFrame, int, int]:
    """
    Vectorize a dataset split into a pandas DataFrame using batched SBERT encoding.
    """
    start_time = time.time()
    total_records = len(split_dataset)
    print(f"\n[INFO] Starting batch vectorization for '{split_name}' split ({total_records:,} records)...", flush=True)

    # Step A: Parse raw texts into structured dicts & build unified strings
    print(f"  [{split_name.upper()}] Step A: Parsing raw texts into structured dicts...", flush=True)
    parsed_resumes = []
    parsed_jobs = []
    resume_texts = []
    job_texts = []
    sample_ids = []
    labels = []

    success_count = 0
    fail_count = 0

    step_a_start = time.time()
    for idx, record in enumerate(split_dataset):
        sample_id = f"{split_name}_{idx}"
        r_raw = record.get("resume", "")
        j_raw = record.get("jd", "")
        lbl = record.get("label", "")

        try:
            r_dict = parse_raw_resume(r_raw)
            j_dict = parse_raw_jd(j_raw)

            r_text = build_resume_text(r_dict)
            j_text = build_job_text(j_dict)

            parsed_resumes.append(r_dict)
            parsed_jobs.append(j_dict)
            resume_texts.append(r_text)
            job_texts.append(j_text)
            sample_ids.append(sample_id)
            labels.append(lbl)
            success_count += 1
        except Exception as err:
            print(f"[ERROR] Failed parsing record {sample_id}: {err}", flush=True)
            fail_count += 1

        if (idx + 1) % 10000 == 0 or (idx + 1) == total_records:
            elapsed_a = time.time() - step_a_start
            print(f"    - Parsed {idx + 1:,}/{total_records:,} texts ({elapsed_a:.1f}s)...", flush=True)

    # Step B: Bulk SBERT Batched Embedding Generation
    print(f"  [{split_name.upper()}] Step B: Generating SBERT embeddings in bulk batches (batch_size={sbert_batch_size})...", flush=True)
    step_b_start = time.time()
    r_embs = model.encode(
        resume_texts,
        batch_size=sbert_batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    j_embs = model.encode(
        job_texts,
        batch_size=sbert_batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    print(f"    - SBERT embeddings generated in {time.time() - step_b_start:.1f}s.", flush=True)

    # Step C: Bulk Cosine Similarity via Dot Product
    print(f"  [{split_name.upper()}] Step C: Computing bulk semantic similarity scores...", flush=True)
    semantic_scores = np.round((r_embs * j_embs).sum(axis=1), 4)

    # Step D: Assemble exact 20-feature tabular rows
    print(f"  [{split_name.upper()}] Step D: Assembling 20-feature tabular rows...", flush=True)
    from ai.matching.feature_engineering import (
        compute_education_features,
        compute_experience_features,
        compute_project_certification_features,
        compute_skill_features,
    )

    rows: List[Dict[str, any]] = []
    for idx in range(len(parsed_resumes)):
        r_dict = parsed_resumes[idx]
        j_dict = parsed_jobs[idx]
        sem_score = float(semantic_scores[idx])

        feats: Dict[str, any] = {}
        feats.update(compute_skill_features(r_dict, j_dict))
        feats["semantic_similarity_overall"] = sem_score
        feats.update(compute_experience_features(r_dict, j_dict))
        feats.update(compute_education_features(r_dict, j_dict))
        feats.update(compute_project_certification_features(r_dict, j_dict))

        # Integrity Validation
        if len(feats) != 20:
            raise ValueError(f"Record {sample_ids[idx]}: Expected 20 features, got {len(feats)}")

        for k in FEATURE_KEYS:
            val = feats[k]
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise TypeError(f"Record {sample_ids[idx]}: Feature '{k}' non-numeric {type(val)}")
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                raise ValueError(f"Record {sample_ids[idx]}: Feature '{k}' has NaN/Inf ({val})")

        row_dict = {"sample_id": sample_ids[idx]}
        for k in FEATURE_KEYS:
            row_dict[k] = feats[k]
        row_dict["label"] = labels[idx]

        rows.append(row_dict)

    df = pd.DataFrame(rows)
    elapsed = time.time() - start_time
    print(
        f"[SUCCESS] '{split_name}' vectorized in {elapsed:.1f}s ({elapsed/60:.2f} min). "
        f"Success: {success_count:,}, Failed: {fail_count:,}",
        flush=True,
    )

    return df, success_count, fail_count


def save_as_parquet(df: pd.DataFrame, output_path: str) -> int:
    """Save a vectorized DataFrame to Apache Parquet format."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    table = pa.Table.from_pandas(df)
    pq.write_table(table, output_path, compression="snappy")
    size_bytes = os.path.getsize(output_path)
    return size_bytes


def main():
    print("=" * 70, flush=True)
    print("M2 HIGH-PERFORMANCE DATASET FEATURE VECTORIZATION & CACHING", flush=True)
    print("=" * 70, flush=True)

    total_pipeline_start = time.time()

    # 1. Pre-load SBERT model once
    print("[STEP 1/4] Pre-loading SBERT embedding model (all-MiniLM-L6-v2)...", flush=True)
    model = load_embedding_model()

    # 2. Load dataset splits
    print("[STEP 2/4] Loading HuggingFace dataset 'med2425/resume-job-fit-merged-v1'...", flush=True)
    ds = datasets.load_dataset("med2425/resume-job-fit-merged-v1")
    train_ds = ds["train"]
    test_ds = ds["test"]

    # 3. Vectorize Train split
    print("\n[STEP 3/4] Vectorizing Train Split (80,017 samples)...", flush=True)
    train_df, train_success, train_fail = vectorize_split_batched(train_ds, "train", model=model)
    train_size_bytes = save_as_parquet(train_df, TRAIN_PARQUET_PATH)
    print(f"Saved: {TRAIN_PARQUET_PATH} ({train_size_bytes / (1024*1024):.2f} MB)", flush=True)

    # 4. Vectorize Test split
    print("\n[STEP 4/4] Vectorizing Test Split (13,716 samples)...", flush=True)
    test_df, test_success, test_fail = vectorize_split_batched(test_ds, "test", model=model)
    test_size_bytes = save_as_parquet(test_df, TEST_PARQUET_PATH)
    print(f"Saved: {TEST_PARQUET_PATH} ({test_size_bytes / (1024*1024):.2f} MB)", flush=True)

    total_elapsed = time.time() - total_pipeline_start
    print("\n" + "=" * 70, flush=True)
    print(
        f"ALL SPLITS VECTORIZED & CACHED SUCCESSFULLY IN {total_elapsed / 60:.2f} MINUTES ({total_elapsed:.1f} SECONDS)",
        flush=True,
    )
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
