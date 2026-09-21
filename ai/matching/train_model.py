"""
LightGBM Model Training and Evaluation Pipeline for M2 ML Resume Matching.

This script trains a LightGBM multi-class classifier to predict candidate-job fit
('No Fit': 0, 'Potential Fit': 1, 'Good Fit': 2) based on 20 extracted tabular features.

Pipeline Workflow:
1. Load vectorized train and test datasets from Parquet cache.
2. Select exact 20 numerical feature columns in prescribed order.
3. Encode string target labels into integer class IDs (No Fit -> 0, Potential Fit -> 1, Good Fit -> 2).
4. Perform an 85/15 stratified train/validation split from train_features.parquet (random_state=42).
5. Preserve test_features.parquet untouched for final out-of-sample evaluation.
6. Instantiate and train LGBMClassifier with `class_weight='balanced'` and `random_state=42`.
7. Compute predictions and predicted probability distributions on validation and test sets.
8. Evaluate metrics: Accuracy, Macro Precision, Macro Recall, Macro F1, Balanced Accuracy,
   Per-class Metrics (Precision/Recall/F1), and Confusion Matrix.
9. Persist trained model, feature order, label mapping, and training metadata to disk.
"""

import json
import os
import time
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Exact 20 feature columns in prescribed order
FEATURE_COLUMNS = [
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

# Explicit Target Label Mapping
LABEL_MAPPING: Dict[str, int] = {
    "No Fit": 0,
    "Potential Fit": 1,
    "Good Fit": 2,
}
REVERSE_LABEL_MAPPING: Dict[int, str] = {v: k for k, v in LABEL_MAPPING.items()}
TARGET_NAMES = ["No Fit", "Potential Fit", "Good Fit"]

# Data File Paths
TRAIN_PARQUET_PATH = "data/processed/train_features.parquet"
TEST_PARQUET_PATH = "data/processed/test_features.parquet"

# Output Model Paths
MODEL_DIR = "models"
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "lightgbm_matcher.joblib")
METADATA_SAVE_PATH = os.path.join(MODEL_DIR, "training_metadata.json")


def load_and_prepare_data(
    train_path: str = TRAIN_PARQUET_PATH,
    test_path: str = TEST_PARQUET_PATH,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Load vectorized parquet datasets, isolate feature columns, map labels,
    and create an 85/15 stratified train/validation split.

    Returns:
        Tuple containing (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training dataset not found at '{train_path}'")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test dataset not found at '{test_path}'")

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    # Verify all 20 feature columns exist
    missing_train_feats = set(FEATURE_COLUMNS) - set(train_df.columns)
    missing_test_feats = set(FEATURE_COLUMNS) - set(test_df.columns)
    if missing_train_feats:
        raise KeyError(f"Train Parquet missing features: {missing_train_feats}")
    if missing_test_feats:
        raise KeyError(f"Test Parquet missing features: {missing_test_feats}")

    # Extract strictly the 20 features in prescribed order (excluding sample_id, metadata, labels)
    X_train_full = train_df[FEATURE_COLUMNS].copy()
    y_train_full = train_df["label"].map(LABEL_MAPPING)

    X_test = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df["label"].map(LABEL_MAPPING)

    if y_train_full.isnull().any():
        raise ValueError("Unmapped target labels found in train_features.parquet!")
    if y_test.isnull().any():
        raise ValueError("Unmapped target labels found in test_features.parquet!")

    # Perform 85/15 Stratified Train/Validation Split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train_full,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, split_name: str
) -> Dict[str, Any]:
    """
    Compute full classification evaluation metrics including per-class details
    and probability outputs for calibration analysis.
    """
    acc = accuracy_score(y_true, y_pred)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred).tolist()

    cls_report = classification_report(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "split": split_name,
        "sample_count": len(y_true),
        "accuracy": float(acc),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(bal_acc),
        "per_class_report": cls_report,
        "confusion_matrix": cm,
        "mean_max_predicted_probability": float(np.mean(np.max(y_prob, axis=1))),
    }

    return metrics


def build_and_train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> LGBMClassifier:
    """
    Instantiate and train LightGBM Classifier with class weight balancing.
    """
    model = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        class_weight="balanced",
        random_state=random_state,
        n_estimators=100,
        learning_rate=0.1,
        verbose=-1,
    )

    model.fit(X_train, y_train)
    return model


def run_training_pipeline() -> Tuple[LGBMClassifier, Dict[str, Any]]:
    """
    Run complete ML training and evaluation workflow:
    - Loads train/val/test data
    - Trains LightGBM model
    - Computes metrics & probabilities on val and test splits
    - Saves model artifact and metadata
    """
    start_time = time.time()
    print("=" * 70)
    print("M2 LIGHTGBM MATCHING MODEL TRAINING & EVALUATION PIPELINE")
    print("=" * 70)

    # 1. Load and split data
    print("\n[STEP 1/5] Loading data and generating 85/15 stratified train/val split...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare_data()
    print(f"  - Train set size:      {len(X_train):,} samples")
    print(f"  - Validation set size: {len(X_val):,} samples")
    print(f"  - Test set size:       {len(X_test):,} samples (Untouched out-of-sample)")

    # 2. Build and train LightGBM classifier
    print("\n[STEP 2/5] Training LGBMClassifier (class_weight='balanced', random_state=42)...")
    model = build_and_train_model(X_train, y_train)
    print("  - Model training complete.")

    # 3. Validation Evaluation & Probability Outputs
    print("\n[STEP 3/5] Evaluating on Validation Set...")
    val_pred = model.predict(X_val)
    val_prob = model.predict_proba(X_val)
    val_metrics = evaluate_predictions(y_val.to_numpy(), val_pred, val_prob, "validation")

    print(f"  - Validation Accuracy:          {val_metrics['accuracy']:.4f}")
    print(f"  - Validation Balanced Accuracy: {val_metrics['balanced_accuracy']:.4f}")
    print(f"  - Validation Macro F1:          {val_metrics['macro_f1']:.4f}")

    # 4. Out-of-Sample Test Evaluation & Probability Outputs
    print("\n[STEP 4/5] Evaluating on Final Out-of-Sample Test Set...")
    test_pred = model.predict(X_test)
    test_prob = model.predict_proba(X_test)
    test_metrics = evaluate_predictions(y_test.to_numpy(), test_pred, test_prob, "test")

    print(f"  - Test Accuracy:          {test_metrics['accuracy']:.4f}")
    print(f"  - Test Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print(f"  - Test Macro F1:          {test_metrics['macro_f1']:.4f}")

    # 5. Persist artifacts
    print("\n[STEP 5/5] Saving model artifacts and metadata...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_SAVE_PATH)
    print(f"  - Model saved to: '{MODEL_SAVE_PATH}'")

    metadata = {
        "model_type": "LGBMClassifier",
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "label_mapping": LABEL_MAPPING,
        "target_names": TARGET_NAMES,
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "hyperparameters": model.get_params(),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "training_time_seconds": round(time.time() - start_time, 2),
    }

    with open(METADATA_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"  - Training metadata saved to: '{METADATA_SAVE_PATH}'")

    print("\n" + "=" * 70)
    print("TRAINING & EVALUATION PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)

    return model, metadata


if __name__ == "__main__":
    run_training_pipeline()
