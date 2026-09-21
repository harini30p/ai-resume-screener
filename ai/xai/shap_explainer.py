"""
SHAP / XAI Explanation Module for LightGBM Resume Matcher (M2).

This module provides interpretability for the trained LightGBM multi-class
classification model that predicts candidate-job fit. It uses SHAP
(SHapley Additive exPlanations) TreeExplainer to compute feature contribution
values for each of the 3 output classes.

═══════════════════════════════════════════════════════════════════════════════
CRITICAL DISTINCTION — Model Contribution vs. Actual Resume/JD Evidence
═══════════════════════════════════════════════════════════════════════════════

  ● Model Contribution (SHAP Values):
    Quantifies how much each NUMERICAL feature pushes the model's output
    logit/probability higher or lower compared to the baseline expectation.
    SHAP values describe statistical model behavior and feature influence.
    They are NOT causal effects, NOT real-world hiring judgments, and NOT
    guarantees about a candidate's suitability.

  ● Actual Resume / JD Evidence:
    Ground-truth extracted textual facts from candidate resumes and job
    descriptions (e.g., specific skills listed, job titles held, degrees
    earned). This evidence lives in the parsed resume and JD data — NOT in
    the SHAP output.

  SHAP explains WHY the model made a given prediction in terms of its
  input features. To understand WHAT the candidate actually wrote, one
  must consult the parsed resume and job description content separately.
  This module does NOT connect SHAP values to raw resume/JD text.
═══════════════════════════════════════════════════════════════════════════════
"""

import math
import os
import sys
from typing import Dict, Any, List, Union, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
import shap

# ---------------------------------------------------------------------------
# Constants — must mirror train_model.py exactly
# ---------------------------------------------------------------------------

# Exact 20 feature columns in the SAME order used during model training.
# Changing this order or adding/removing features would break SHAP alignment.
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

# Explicit target label mapping — preserved from training.
LABEL_MAPPING: Dict[str, int] = {
    "No Fit": 0,
    "Potential Fit": 1,
    "Good Fit": 2,
}
REVERSE_LABEL_MAPPING: Dict[int, str] = {v: k for k, v in LABEL_MAPPING.items()}
TARGET_NAMES = ["No Fit", "Potential Fit", "Good Fit"]

# Default path to the trained model artifact.
DEFAULT_MODEL_PATH = os.path.join("models", "lightgbm_matcher.joblib")


# ---------------------------------------------------------------------------
# MatcherExplainer class
# ---------------------------------------------------------------------------
class MatcherExplainer:
    """
    SHAP TreeExplainer wrapper for the trained LightGBM Resume Matcher model.

    This class provides:
      - Global feature importance (mean |SHAP|) across all samples and classes.
      - Per-class feature importance (mean |SHAP| within each class output).
      - Local prediction explanations (SHAP contributions for a single sample).

    NOTE: SHAP values produced by this class are MODEL CONTRIBUTIONS —
    they describe the model's internal reasoning, not real-world causal
    effects or raw resume/JD text evidence.
    """

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH) -> None:
        """
        Load the persisted LightGBM model and initialize SHAP TreeExplainer.

        Args:
            model_path: Path to the joblib-serialized LGBMClassifier.

        Raises:
            FileNotFoundError: If the model file does not exist.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model artifact not found at '{model_path}'")

        self.model = joblib.load(model_path)
        self.explainer = shap.TreeExplainer(self.model)
        self.feature_names: List[str] = list(FEATURE_COLUMNS)
        self.class_names: List[str] = list(TARGET_NAMES)

    # -------------------------------------------------------------------
    # Input validation
    # -------------------------------------------------------------------
    def validate_feature_vector(
        self,
        feature_vector: Union[Dict[str, Any], pd.DataFrame, pd.Series, np.ndarray, List[float]],
    ) -> pd.DataFrame:
        """
        Validate and normalise an input feature vector into a single-row DataFrame
        with the exact 20 features in training order.

        Validation checks:
          1. Contains exactly the 20 expected features.
          2. Feature order matches FEATURE_COLUMNS.
          3. All values are finite numeric (no NaN, Inf, bool, or string types).

        Args:
            feature_vector: Input in any of the accepted formats.

        Returns:
            pd.DataFrame with shape (1, 20) or (N, 20) and correct column order.

        Raises:
            KeyError:   If required features are missing.
            ValueError: If feature count is wrong or values are non-finite.
            TypeError:  If values are non-numeric or input type is unsupported.
        """
        if isinstance(feature_vector, dict):
            missing = set(FEATURE_COLUMNS) - set(feature_vector.keys())
            if missing:
                raise KeyError(f"Input dict missing required features: {sorted(missing)}")
            row = [feature_vector[k] for k in FEATURE_COLUMNS]
            df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

        elif isinstance(feature_vector, pd.DataFrame):
            missing = set(FEATURE_COLUMNS) - set(feature_vector.columns)
            if missing:
                raise KeyError(f"Input DataFrame missing required features: {sorted(missing)}")
            df = feature_vector[FEATURE_COLUMNS].copy()

        elif isinstance(feature_vector, pd.Series):
            missing = set(FEATURE_COLUMNS) - set(feature_vector.index)
            if missing:
                raise KeyError(f"Input Series missing required features: {sorted(missing)}")
            df = pd.DataFrame(
                [feature_vector[FEATURE_COLUMNS].values], columns=FEATURE_COLUMNS
            )

        elif isinstance(feature_vector, (np.ndarray, list)):
            arr = np.array(feature_vector, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.shape[1] != len(FEATURE_COLUMNS):
                raise ValueError(
                    f"Expected feature array with {len(FEATURE_COLUMNS)} columns, "
                    f"got {arr.shape[1]}. "
                    f"When passing a list/array, elements must be in FEATURE_COLUMNS order."
                )
            df = pd.DataFrame(arr, columns=FEATURE_COLUMNS)

        else:
            raise TypeError(
                f"Unsupported feature_vector type: {type(feature_vector).__name__}. "
                f"Accepted types: dict, DataFrame, Series, ndarray, list."
            )

        # Validate: every cell must be a finite numeric value (not bool).
        for col in FEATURE_COLUMNS:
            for v in df[col].values:
                if isinstance(v, bool) or not isinstance(v, (int, float, np.number)):
                    raise TypeError(
                        f"Feature '{col}' contains non-numeric value: {v!r} "
                        f"(type={type(v).__name__})"
                    )
                if math.isnan(v) or math.isinf(v):
                    raise ValueError(
                        f"Feature '{col}' contains non-finite value: {v}"
                    )

        return df

    # -------------------------------------------------------------------
    # SHAP value computation
    # -------------------------------------------------------------------
    def get_shap_values(self, df: pd.DataFrame) -> np.ndarray:
        """
        Compute raw SHAP values for every sample in *df*.

        Returns:
            np.ndarray of shape (n_samples, n_features, n_classes).
            Handles the two output formats produced by different SHAP versions:
              - List of 2-D arrays (one per class) → stacked along last axis.
              - Single 3-D array → returned directly.
        """
        shap_res = self.explainer.shap_values(df)

        if isinstance(shap_res, list):
            # Older SHAP: list of [n_samples × n_features] per class
            shap_arr = np.stack(shap_res, axis=-1)
        elif isinstance(shap_res, np.ndarray):
            shap_arr = shap_res
            if shap_arr.ndim == 2:
                # Safety: if only one class slice was returned, add axis
                shap_arr = shap_arr[:, :, np.newaxis]
        else:
            shap_arr = np.array(shap_res)

        return shap_arr  # (N, 20, 3)

    # -------------------------------------------------------------------
    # Global importance
    # -------------------------------------------------------------------
    def compute_global_importance(self, dataset: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute global mean |SHAP| feature importance, both overall and per class.

        The "overall" importance averages absolute SHAP values across all samples
        and all 3 classes. The "per-class" importance averages only within each
        class output column.

        NOTE: These importance scores describe the model's reliance on each
        feature — they do NOT indicate causal importance in real-world hiring.

        Args:
            dataset: DataFrame or compatible input with the 20 feature columns.

        Returns:
            Dict with keys:
              - overall_feature_importance:   {feature_name: mean_abs_shap, ...}
              - per_class_feature_importance: {class_name: {feature: val, ...}, ...}
              - sample_count:                 number of samples used
        """
        df_valid = self.validate_feature_vector(dataset)
        shap_vals = self.get_shap_values(df_valid)  # (N, 20, 3)

        # Overall: mean |SHAP| across samples and classes
        overall_imp = np.mean(np.abs(shap_vals), axis=(0, 2))
        overall_ranking = dict(
            sorted(
                zip(FEATURE_COLUMNS, overall_imp.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )
        )

        # Per-class: mean |SHAP| across samples, within each class column
        per_class_ranking: Dict[str, Dict[str, float]] = {}
        for class_idx, class_name in REVERSE_LABEL_MAPPING.items():
            class_imp = np.mean(np.abs(shap_vals[:, :, class_idx]), axis=0)
            per_class_ranking[class_name] = dict(
                sorted(
                    zip(FEATURE_COLUMNS, class_imp.tolist()),
                    key=lambda x: x[1],
                    reverse=True,
                )
            )

        return {
            "overall_feature_importance": overall_ranking,
            "per_class_feature_importance": per_class_ranking,
            "sample_count": len(df_valid),
        }

    # -------------------------------------------------------------------
    # Local (single-sample) explanation
    # -------------------------------------------------------------------
    def explain_prediction(
        self,
        feature_vector: Union[Dict[str, Any], pd.DataFrame, pd.Series, np.ndarray, List[float]],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Explain the model prediction for a SINGLE candidate-job feature vector.

        Returns a dict containing:
          - predicted_class_id:          int (0, 1, or 2)
          - predicted_class_name:        str ("No Fit", "Potential Fit", or "Good Fit")
          - predicted_probabilities:     {class_name: probability, ...}
          - shap_contributions_by_class: {class_name: {feature: shap_value, ...}, ...}
          - top_positive_contributors:   list of {feature, shap_value} for predicted class
          - top_negative_contributors:   list of {feature, shap_value} for predicted class
          - disclaimer:                  explanation of what SHAP values represent

        IMPORTANT: The SHAP contributions describe the model's internal feature
        weighting. They do NOT convey what the resume or job description actually
        said. To link a SHAP contribution back to textual evidence, one must
        separately consult the parsed resume and JD data.

        Args:
            feature_vector: A single sample's 20 features in any accepted format.
            top_k: Number of top positive/negative contributors to return.

        Returns:
            Dict with prediction details and SHAP explanation.
        """
        df_single = self.validate_feature_vector(feature_vector).iloc[[0]]

        # Model prediction
        pred_class_id = int(self.model.predict(df_single)[0])
        pred_class_name = REVERSE_LABEL_MAPPING[pred_class_id]
        probs = self.model.predict_proba(df_single)[0]
        prob_dict = {
            class_name: float(probs[class_idx])
            for class_idx, class_name in REVERSE_LABEL_MAPPING.items()
        }

        # SHAP values for this single sample: shape (20, 3)
        shap_vals = self.get_shap_values(df_single)[0]

        # Per-class SHAP contributions
        shap_by_class: Dict[str, Dict[str, float]] = {}
        for class_idx, class_name in REVERSE_LABEL_MAPPING.items():
            class_shaps = shap_vals[:, class_idx]
            shap_by_class[class_name] = {
                feat: float(class_shaps[i]) for i, feat in enumerate(FEATURE_COLUMNS)
            }

        # Top contributors for the PREDICTED class
        pred_class_shaps = shap_vals[:, pred_class_id]
        feat_shap_pairs = list(zip(FEATURE_COLUMNS, pred_class_shaps))

        pos_contributors = sorted(
            [pair for pair in feat_shap_pairs if pair[1] > 0],
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        neg_contributors = sorted(
            [pair for pair in feat_shap_pairs if pair[1] < 0],
            key=lambda x: x[1],
        )[:top_k]

        return {
            "predicted_class_id": pred_class_id,
            "predicted_class_name": pred_class_name,
            "predicted_probabilities": prob_dict,
            "shap_contributions_by_class": shap_by_class,
            "top_positive_contributors": [
                {"feature": f, "shap_value": float(v)} for f, v in pos_contributors
            ],
            "top_negative_contributors": [
                {"feature": f, "shap_value": float(v)} for f, v in neg_contributors
            ],
            "disclaimer": (
                "SHAP values reflect how each numerical feature contributes to the "
                "model's output logit/probability relative to the baseline. They are "
                "NOT causal effects, NOT hiring recommendations, and NOT raw textual "
                "evidence from the resume or job description. To understand what the "
                "candidate actually wrote, consult the parsed resume and JD data."
            ),
        }


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------
def explain_prediction(
    feature_vector: Union[Dict[str, Any], pd.DataFrame, pd.Series, np.ndarray, List[float]],
    model_path: str = DEFAULT_MODEL_PATH,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Convenience function: explain a single feature vector prediction using SHAP.

    Creates a MatcherExplainer instance internally and delegates to its
    explain_prediction method.

    Args:
        feature_vector: 20-feature input in any accepted format.
        model_path:     Path to the joblib model artifact.
        top_k:          Number of top +/- contributors to return.

    Returns:
        Dict with prediction details and SHAP explanation.
    """
    explainer = MatcherExplainer(model_path=model_path)
    return explainer.explain_prediction(feature_vector, top_k=top_k)


# ---------------------------------------------------------------------------
# Validation harness (run as __main__)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("SHAP EXPLAINER -- VALIDATION HARNESS")
    print("=" * 70)

    errors: List[str] = []

    # 1. Syntax / import validation (already passed if we reached here)
    print("\n[CHECK 1/5] Syntax and import validation .............. ", end="")
    print(f"PASSED  (shap=={shap.__version__})")

    # 2. Feature column verification
    print(f"[CHECK 2/5] Feature column count ....................... ", end="")
    if len(FEATURE_COLUMNS) == 20:
        print(f"PASSED  ({len(FEATURE_COLUMNS)} features)")
    else:
        msg = f"FAILED — expected 20, got {len(FEATURE_COLUMNS)}"
        print(msg)
        errors.append(msg)

    # 3. Class mapping verification
    print(f"[CHECK 3/5] Class mapping .............................. ", end="")
    expected_mapping = {0: "No Fit", 1: "Potential Fit", 2: "Good Fit"}
    if REVERSE_LABEL_MAPPING == expected_mapping:
        print("PASSED")
        for cid, cname in REVERSE_LABEL_MAPPING.items():
            print(f"            {cid} = {cname}")
    else:
        msg = f"FAILED — mapping mismatch: {REVERSE_LABEL_MAPPING}"
        print(msg)
        errors.append(msg)

    # 4. Model loading
    print(f"\n[CHECK 4/5] Loading model from '{DEFAULT_MODEL_PATH}' ... ", end="")
    try:
        model = joblib.load(DEFAULT_MODEL_PATH)
        print("PASSED")
        print(f"            Model type: {type(model).__name__}")
        if hasattr(model, "n_features_in_"):
            print(f"            Model n_features_in_: {model.n_features_in_}")
            if model.n_features_in_ != 20:
                msg = f"Model expects {model.n_features_in_} features, script has 20"
                errors.append(msg)
                print(f"            WARNING: {msg}")
    except Exception as e:
        msg = f"FAILED — {e}"
        print(msg)
        errors.append(msg)
        model = None

    # 5. TreeExplainer initialisation
    print(f"[CHECK 5/5] Initialising SHAP TreeExplainer ............ ", end="")
    if model is not None:
        try:
            te = shap.TreeExplainer(model)
            print("PASSED")
            print(f"            Expected value shape: {np.array(te.expected_value).shape}")
        except Exception as e:
            msg = f"FAILED — {e}"
            print(msg)
            errors.append(msg)
    else:
        msg = "SKIPPED (model not loaded)"
        print(msg)

    # Summary
    print("\n" + "=" * 70)
    if errors:
        print(f"VALIDATION COMPLETED WITH {len(errors)} ERROR(S):")
        for err in errors:
            print(f"  ✗ {err}")
        sys.exit(1)
    else:
        print("ALL VALIDATION CHECKS PASSED")
        print("\nFunctions available:")
        print("  * MatcherExplainer(model_path)")
        print("    |-- .validate_feature_vector(feature_vector)")
        print("    |-- .get_shap_values(df)")
        print("    |-- .compute_global_importance(dataset)")
        print("    \\-- .explain_prediction(feature_vector, top_k=5)")
        print("  * explain_prediction(feature_vector, model_path, top_k)")
        print(f"\nSHAP version: {shap.__version__}")
        print(f"Feature count: {len(FEATURE_COLUMNS)}")
        print(f"Class count:   {len(TARGET_NAMES)}")
    print("=" * 70)
