"""
Evidence-Based XAI Explanation Service for Resume Screener (M2).

This module bridges the gap between raw resume/job text evidence and
the statistical SHAP contributions produced by the trained LightGBM model.

═══════════════════════════════════════════════════════════════════════════════
CONCEPTUAL EXPLANATION CHAIN
═══════════════════════════════════════════════════════════════════════════════
  1. Job Requirements (Extracted from raw JD text)
  2. Resume Evidence (Extracted strictly from raw Resume text)
  3. Match / Gap / Related Classification (Direct Match vs. Unconfirmed vs. Related)
  4. SHAP Model Contributions (Feature influence on LightGBM fit prediction)
  5. Human-Readable Explanation (Evidence-backed narrative synthesis)
  6. Actionable Feedback & Uncertainty Notes (Concrete suggestions + boundary caveats)

═══════════════════════════════════════════════════════════════════════════════
GOVERNING PRINCIPLES
═══════════════════════════════════════════════════════════════════════════════
  • Grounded Evidence: All candidate facts must come strictly from the provided
    resume text. Never invent skills, experience, education, degrees, dates, or titles.
  • Distinguish Matches:
      - Direct Match: Skill/criterion explicitly found in resume.
      - Unsupported / Unconfirmed: Skill not found in resume. Wording must be:
        "Not explicitly confirmed in the provided resume." (Do not claim the candidate
        definitely lacks the skill in real life).
      - Related Skill: If a required skill is unconfirmed but a recognized related
        technology is present (e.g., JD requires TensorFlow, resume mentions PyTorch),
        state: "PyTorch is explicitly mentioned in the resume and is related to
        TensorFlow, but TensorFlow itself is not explicitly confirmed."
  • SHAP Separation: SHAP values represent internal model feature weighting relative
    to training baselines. They are NOT causal hiring facts and NOT resume proof.
  • Fit Prediction Only: Predictions assess "No Fit", "Potential Fit", or "Good Fit",
    never "hiring probability" or "job performance".
"""

import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Ensure workspace root is in python path for standalone or package execution
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import pandas as pd

from ai.matching.skill_matcher import extract_job_skills, extract_resume_skills, normalize_skill
from ai.parsing.raw_text_adapter import parse_raw_jd, parse_raw_resume
from ai.xai.shap_explainer import (
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    LABEL_MAPPING,
    REVERSE_LABEL_MAPPING,
    TARGET_NAMES,
    MatcherExplainer,
)

# ---------------------------------------------------------------------------
# Related Skills Ontology / Mapping for Contextual Gap Analysis
# ---------------------------------------------------------------------------
RELATED_SKILLS_ONTOLOGY: Dict[str, Set[str]] = {
    # Deep Learning / ML Frameworks
    "tensorflow": {"pytorch", "keras", "deep learning", "machine learning", "scikit-learn"},
    "pytorch": {"tensorflow", "keras", "deep learning", "machine learning", "scikit-learn"},
    "keras": {"tensorflow", "pytorch", "deep learning", "machine learning"},
    "scikit-learn": {"machine learning", "pandas", "numpy", "data science"},
    "machine learning": {"deep learning", "data science", "nlp", "artificial intelligence", "pandas", "numpy", "scikit-learn"},
    "deep learning": {"machine learning", "neural networks", "nlp", "tensorflow", "pytorch"},
    "nlp": {"natural language processing", "machine learning", "deep learning", "spacy", "nltk"},
    "natural language processing": {"nlp", "machine learning", "deep learning"},
    "artificial intelligence": {"machine learning", "deep learning", "data science"},
    "data science": {"machine learning", "data analysis", "pandas", "numpy", "python", "sql"},
    "data analysis": {"pandas", "numpy", "sql", "tableau", "power bi", "excel", "data science"},
    "pandas": {"numpy", "data analysis", "data science", "sql", "python"},
    "numpy": {"pandas", "data science", "machine learning", "python"},

    # Frontend Frameworks & Languages
    "react": {"angular", "vue", "javascript", "typescript", "frontend", "node.js"},
    "angular": {"react", "vue", "javascript", "typescript", "frontend"},
    "vue": {"react", "angular", "javascript", "typescript", "frontend"},
    "javascript": {"typescript", "react", "angular", "vue", "node.js", "html", "css"},
    "typescript": {"javascript", "react", "angular", "node.js"},
    "html": {"css", "javascript", "frontend"},
    "css": {"html", "javascript", "frontend"},

    # Backend Frameworks & Languages
    "django": {"flask", "fastapi", "python", "backend"},
    "flask": {"django", "fastapi", "python", "backend"},
    "fastapi": {"flask", "django", "python", "backend", "rest api"},
    "spring": {"java", "backend", "microservices"},
    "node.js": {"javascript", "typescript", "express", "backend"},
    "python": {"django", "flask", "fastapi", "pandas", "numpy", "data science"},
    "java": {"spring", "c#", "backend"},
    "c#": {".net", "java", "c++"},
    "c++": {"c", "c#", "java"},

    # Cloud & DevOps
    "aws": {"azure", "gcp", "cloud", "docker", "kubernetes"},
    "azure": {"aws", "gcp", "cloud"},
    "gcp": {"aws", "azure", "cloud"},
    "docker": {"kubernetes", "containerization", "ci/cd", "devops"},
    "kubernetes": {"docker", "containerization", "cloud", "devops"},
    "git": {"github", "version control", "gitlab"},
    "github": {"git", "version control", "gitlab"},

    # Databases & Big Data
    "mysql": {"postgresql", "oracle", "sql", "mongodb"},
    "postgresql": {"mysql", "oracle", "sql", "mongodb"},
    "mongodb": {"mysql", "postgresql", "sql", "nosql"},
    "oracle": {"mysql", "postgresql", "sql"},
    "sql": {"postgresql", "mysql", "oracle", "mongodb", "database"},
    "spark": {"hadoop", "pyspark", "data engineering", "sql"},

    # BI & Visualization
    "tableau": {"power bi", "data visualization", "excel"},
    "power bi": {"tableau", "data visualization", "excel"},
    "excel": {"tableau", "power bi", "data analysis"},

    # APIs & Process
    "rest api": {"api", "fastapi", "flask", "django", "node.js"},
    "api": {"rest api", "fastapi", "flask", "django"},
    "agile": {"scrum", "project management", "kanban"},
    "scrum": {"agile", "project management"},
    "project management": {"agile", "scrum", "leadership"},
    "leadership": {"project management", "communication"},
    "communication": {"leadership", "project management"},
}


class ExplanationService:
    """
    Evidence-based XAI explanation service for the LightGBM Resume Screener model.

    Coordinates:
      1. Structural text analysis of Resume & JD (Evidence extraction).
      2. Requirement fulfillment classification (Direct match, Unsupported, Related).
      3. SHAP TreeExplainer model contribution analysis.
      4. Grounded narrative generation, actionable feedback, and uncertainty notes.
    """

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH) -> None:
        """Initialize the explanation service with the underlying SHAP explainer."""
        self.model_path = model_path
        self.matcher_explainer = MatcherExplainer(model_path=model_path)

    def analyze_requirements_and_evidence(
        self,
        raw_resume_text: str,
        raw_jd_text: str,
    ) -> Dict[str, Any]:
        """
        Analyze raw resume and JD text to extract verified evidence and categorize
        requirements into Direct Match, Unsupported, or Related Skills.
        """
        # Parse into structured sections
        resume_dict = parse_raw_resume(raw_resume_text)
        jd_dict = parse_raw_jd(raw_jd_text)

        # Extract normalized skill lists
        candidate_skills = extract_resume_skills(resume_dict)
        required_skills = extract_job_skills(jd_dict)

        candidate_skill_set = set(candidate_skills)
        matched_reqs: List[Dict[str, Any]] = []
        unsupported_reqs: List[Dict[str, Any]] = []
        related_reqs: List[Dict[str, Any]] = []
        evidence_items: List[Dict[str, Any]] = []

        # 1. Evaluate Job Requirements
        for req in required_skills:
            req_norm = normalize_skill(req)
            if req_norm in candidate_skill_set:
                matched_reqs.append({
                    "requirement": req,
                    "status": "Direct Match",
                    "evidence_snippet": f"Explicitly mentioned in resume (identified as '{req_norm}')",
                    "confidence": "High",
                })
            else:
                # Check for related skills
                related_candidates = RELATED_SKILLS_ONTOLOGY.get(req_norm, set())
                found_related = [cand for cand in related_candidates if cand in candidate_skill_set]

                if found_related:
                    rel_str = ", ".join(f"'{s}'" for s in found_related)
                    explanation_str = (
                        f"{found_related[0].title()} is explicitly mentioned in the resume and is related to "
                        f"{req.title()}, but {req.title()} itself is not explicitly confirmed."
                    )
                    related_reqs.append({
                        "required_skill": req,
                        "related_skills_found": found_related,
                        "status": "Related Skill Identified",
                        "explanation": explanation_str,
                    })
                else:
                    unsupported_reqs.append({
                        "requirement": req,
                        "status": "Unsupported / Unconfirmed",
                        "explanation": f"'{req}' was not explicitly confirmed in the provided resume.",
                        "confidence": "Unconfirmed",
                    })

        # 2. Extract Document Evidence (Grounded Facts)
        # Skills evidence
        if candidate_skills:
            evidence_items.append({
                "category": "Candidate Skills",
                "source": "Resume",
                "fact": f"Candidate explicitly listed {len(candidate_skills)} skills: {', '.join(candidate_skills)}",
            })
        else:
            evidence_items.append({
                "category": "Candidate Skills",
                "source": "Resume",
                "fact": "No explicit skills found in resume skills section/text.",
            })

        # Education evidence
        education_entries = resume_dict.get("education", [])
        if education_entries:
            for idx, edu in enumerate(education_entries):
                deg_info = edu.get("degree", {})
                lvl = deg_info.get("level", "Degree")
                field = deg_info.get("field", "Unspecified Field")
                evidence_items.append({
                    "category": "Education",
                    "source": "Resume",
                    "fact": f"Listed credential #{idx+1}: {lvl} in {field}",
                })
        else:
            evidence_items.append({
                "category": "Education",
                "source": "Resume",
                "fact": "No explicit education credentials identified in parsed resume.",
            })

        # Experience evidence
        experience_entries = resume_dict.get("experience", [])
        if experience_entries:
            for idx, exp in enumerate(experience_entries):
                title = exp.get("title", "Experience Entry")
                techs = exp.get("technical_environment", {}).get("technologies", [])
                tech_str = f" with tools: {', '.join(techs)}" if techs else ""
                evidence_items.append({
                    "category": "Work Experience",
                    "source": "Resume",
                    "fact": f"Role #{idx+1}: {title}{tech_str}",
                })
        else:
            evidence_items.append({
                "category": "Work Experience",
                "source": "Resume",
                "fact": "No explicit work experience entries identified in parsed resume.",
            })

        # Projects evidence
        project_entries = resume_dict.get("projects", [])
        if project_entries:
            evidence_items.append({
                "category": "Projects",
                "source": "Resume",
                "fact": f"Candidate listed {len(project_entries)} project(s).",
            })

        # Summary evidence
        summary_text = resume_dict.get("summary")
        if summary_text:
            evidence_items.append({
                "category": "Professional Summary",
                "source": "Resume",
                "fact": f"Summary statement provided ({len(summary_text)} chars).",
            })

        # Job title / requirement evidence
        job_title = jd_dict.get("job_title", "Target Role")
        if job_title:
            evidence_items.append({
                "category": "Target Role",
                "source": "Job Description",
                "fact": f"Target Position: {job_title}",
            })
        if required_skills:
            evidence_items.append({
                "category": "Required Skills",
                "source": "Job Description",
                "fact": f"Job specifies {len(required_skills)} required skill(s): {', '.join(required_skills)}",
            })

        return {
            "matched_requirements": matched_reqs,
            "unsupported_requirements": unsupported_reqs,
            "related_requirements": related_reqs,
            "evidence": evidence_items,
            "resume_dict": resume_dict,
            "jd_dict": jd_dict,
        }

    def generate_actionable_feedback(
        self,
        unsupported_reqs: List[Dict[str, Any]],
        related_reqs: List[Dict[str, Any]],
        resume_dict: Dict[str, Any],
        predicted_class_name: str,
    ) -> List[str]:
        """
        Generate grounded, constructive feedback for improving candidate-job alignment.
        """
        feedback: List[str] = []

        # Feedback on related skills
        for rel in related_reqs:
            req = rel["required_skill"]
            rel_found = rel.get("related_skills_found", [])
            rel_str = "/".join(rel_found) if rel_found else "related tools"
            feedback.append(
                f"Highlight specific project or work experience using {rel_str} to demonstrate transferability "
                f"to the required '{req}', or explicitly add '{req}' if you have practical experience with it."
            )

        # Feedback on unsupported skills
        if unsupported_reqs:
            missing_names = [u["requirement"] for u in unsupported_reqs[:4]]
            feedback.append(
                f"The following required skill(s) were not explicitly confirmed in the resume: {', '.join(missing_names)}. "
                f"If you have experience with these technologies, ensure they are explicitly listed in your skills and project descriptions."
            )

        # Feedback on structural sections
        if not resume_dict.get("summary"):
            feedback.append(
                "Consider adding a concise Professional Summary at the top of the resume highlighting core competencies and domain focus."
            )
        if not resume_dict.get("projects"):
            feedback.append(
                "Include a Key Projects section demonstrating practical application of key technical skills."
            )
        if not resume_dict.get("certifications"):
            feedback.append(
                "If you hold relevant professional certifications or specialized training, add a dedicated Certifications section."
            )

        if not feedback:
            feedback.append(
                "The candidate profile shows strong explicit alignment with the stated job requirements."
            )

        return feedback

    def generate_uncertainty_notes(
        self,
        probabilities: Dict[str, float],
        unsupported_reqs: List[Dict[str, Any]],
        related_reqs: List[Dict[str, Any]],
        evidence_analysis: Dict[str, Any],
    ) -> List[str]:
        """
        Identify areas of uncertainty, parsing limitations, and classification confidence boundaries.
        """
        notes: List[str] = []

        # 1. Probability closeness check
        sorted_probs = sorted(probabilities.values(), reverse=True)
        top_prob = sorted_probs[0]
        second_prob = sorted_probs[1] if len(sorted_probs) > 1 else 0.0
        prob_margin = top_prob - second_prob

        if prob_margin < 0.15:
            notes.append(
                f"Model prediction confidence margin is narrow (top probability {top_prob:.1%} vs. runner-up {second_prob:.1%}). "
                "Review evidence carefully as the candidate is close to the decision boundary."
            )
        elif top_prob < 0.50:
            notes.append(
                f"Top predicted class has plural but sub-50% probability ({top_prob:.1%}), reflecting moderate uncertainty in classification."
            )

        # 2. Unconfirmed requirements note
        if unsupported_reqs:
            notes.append(
                f"{len(unsupported_reqs)} required skill(s) were not explicitly confirmed in the resume. "
                "Absence of mention in text does not definitively prove the candidate lacks the skill in real life."
            )

        # 3. Related skills substitution note
        if related_reqs:
            notes.append(
                f"{len(related_reqs)} requirement(s) matched via related/adjacent technologies. "
                "Recruiter evaluation is recommended to verify if adjacent experience meets role-specific needs."
            )

        # 4. Parsing limitation disclaimer
        notes.append(
            "Parser operates deterministically on raw text. Non-standard formatting, tables, or scanned text may affect section extraction."
        )

        return notes

    def synthesize_candidate_facing_explanation(
        self,
        predicted_class_name: str,
        matched_reqs: List[Dict[str, Any]],
        unsupported_reqs: List[Dict[str, Any]],
        related_reqs: List[Dict[str, Any]],
        resume_dict: Dict[str, Any],
        jd_dict: Dict[str, Any],
    ) -> Dict[str, str]:
        """
        Generate a clean, concise, recruiter-style candidate-facing explanation.

        Follows the strict reasoning chain:
          Job requirement -> Candidate evidence -> Direct match / Related / Unconfirmed -> Importance to the role -> Overall reasoning -> Actionable feedback.

        No raw SHAP values, feature names, or model internal diagnostics are exposed.
        """
        job_title = jd_dict.get("job_title", "").strip() or "the target role"
        candidate_skills = resume_dict.get("extracted_skills", [])

        matched_names = [m["requirement"].title() for m in matched_reqs]
        unsupported_names = [u["requirement"].title() for u in unsupported_reqs]

        # -------------------------------------------------------------------
        # 1. Alignment Summary (2–4 concise sentences)
        # -------------------------------------------------------------------
        alignment_sentences: List[str] = []

        if predicted_class_name == "No Fit":
            if matched_names:
                matched_str = ", ".join(matched_names[:3])
                alignment_sentences.append(
                    f"The resume demonstrates {matched_str}, but this is not sufficient to establish alignment with the primary technical requirements of the {job_title} role."
                )
                if unsupported_names:
                    unsub_str = ", ".join(unsupported_names[:3])
                    alignment_sentences.append(
                        f"Additionally, the role requires {unsub_str}, which is not explicitly confirmed in the provided resume."
                    )
                else:
                    alignment_sentences.append(
                        f"The resume does not provide direct evidence of the core technical requirements stated in the job description for this position."
                    )
            elif candidate_skills:
                cand_str = ", ".join(s.title() for s in candidate_skills[:3])
                alignment_sentences.append(
                    f"The candidate's resume emphasizes background in {cand_str}, which differs from the primary requirements for the {job_title} role."
                )
                alignment_sentences.append(
                    f"The resume does not provide direct evidence matching the core technical requirements stated in the job description."
                )
            else:
                alignment_sentences.append(
                    f"The resume does not provide direct evidence matching the stated requirements for the {job_title} role."
                )
        else:
            if matched_names:
                matched_str = ", ".join(matched_names[:4])
                alignment_sentences.append(
                    f"The resume directly supports {matched_str} for {job_title}."
                )
            elif candidate_skills:
                cand_str = ", ".join(s.title() for s in candidate_skills[:3])
                alignment_sentences.append(
                    f"The candidate's resume emphasizes background in {cand_str}, which differs from the primary requirements for {job_title}."
                )
            else:
                alignment_sentences.append(
                    f"The resume does not provide explicit evidence matching the stated requirements for {job_title}."
                )

            if related_reqs:
                for rel in related_reqs[:2]:
                    req_title = rel["required_skill"].title()
                    rel_skills = [s.title() for s in rel.get("related_skills_found", [])]
                    rel_str = "/".join(rel_skills) if rel_skills else "related technologies"
                    alignment_sentences.append(
                        f"The candidate has related experience with {rel_str}, but the resume does not directly confirm {req_title}."
                    )

            if unsupported_names:
                unsub_str = ", ".join(unsupported_names[:3])
                verb_phrase = "is not explicitly confirmed" if len(unsupported_names) == 1 else "are not explicitly confirmed"
                alignment_sentences.append(
                    f"Additionally, the role requires {unsub_str}, which {verb_phrase} in the provided resume."
                )
            elif not related_reqs and matched_names:
                alignment_sentences.append(
                    f"The resume directly supports the key technical requirements identified for this role."
                )

        alignment_summary = " ".join(alignment_sentences)

        # -------------------------------------------------------------------
        # 2. Why this result (2–3 concise sentences)
        # -------------------------------------------------------------------
        why_sentences: List[str] = []

        if predicted_class_name == "Good Fit":
            if not unsupported_names and not related_reqs:
                why_sentences.append(
                    f"The candidate demonstrates strong direct alignment across the stated technical requirements and core competencies for {job_title}."
                )
                why_sentences.append(
                    "Because the primary qualifications are directly supported by verified evidence in the resume, the profile aligns closely with the Good Fit classification."
                )
            else:
                why_sentences.append(
                    f"The candidate satisfies the majority of key technical requirements and demonstrated domain experience for {job_title}."
                )
                why_sentences.append(
                    "The breadth of direct alignment across core areas outweighs the minor unconfirmed items, supporting the Good Fit classification."
                )

        elif predicted_class_name == "Potential Fit":
            if related_reqs and unsupported_names:
                unconfirmed_target = related_reqs[0]["required_skill"].title()
                why_sentences.append(
                    f"The candidate demonstrates several of the role's important technical requirements, but {unconfirmed_target} remains unconfirmed."
                )
            elif unsupported_names:
                unconfirmed_target = unsupported_names[0]
                why_sentences.append(
                    f"The candidate satisfies several important qualifications for {job_title}, but {unconfirmed_target} remains unconfirmed."
                )
            else:
                why_sentences.append(
                    f"The candidate satisfies several important qualifications for {job_title}, but one or more stated role expectations remain unconfirmed."
                )
            why_sentences.append(
                "The combination of confirmed capabilities and this specific technical gap supports the Potential Fit classification."
            )

        else:  # No Fit
            if matched_names:
                why_sentences.append(
                    f"The candidate has an isolated overlapping skill, but the main technical requirements of the role are not supported by the provided resume."
                )
                why_sentences.append(
                    f"The substantial difference between the candidate's demonstrated background and the role's primary requirements supports the No Fit classification."
                )
            else:
                why_sentences.append(
                    f"The candidate's background does not align with the core functional domain or primary stated requirements for {job_title}."
                )
                why_sentences.append(
                    "The substantial gap between the role's essential requirements and the confirmed resume qualifications supports the No Fit classification."
                )

        why_this_result = " ".join(why_sentences)

        # -------------------------------------------------------------------
        # 3. What could improve the match (1–2 actionable sentences)
        # -------------------------------------------------------------------
        improve_sentences: List[str] = []

        if predicted_class_name == "No Fit":
            if unsupported_names:
                unsub_str = ", ".join(unsupported_names[:3])
                improve_sentences.append(
                    f"If the candidate has relevant {unsub_str} experience, explicitly describing those skills and how they were applied in projects or work history will help verify alignment."
                )
            else:
                improve_sentences.append(
                    f"If the candidate has relevant technical or domain experience for {job_title}, explicitly describing those skills and how they were applied in projects or work experience would be needed to establish alignment."
                )
        else:
            if related_reqs:
                top_rel = related_reqs[0]
                req_t = top_rel["required_skill"].title()
                improve_sentences.append(
                    f"If the candidate has {req_t} experience, explicitly describing how it was used in projects or work experience would strengthen the match."
                )
            elif unsupported_names:
                unsub_str = ", ".join(unsupported_names[:3])
                improve_sentences.append(
                    f"If the candidate has {unsub_str} experience, explicitly describing how those technologies were applied in work history or projects will help verify alignment."
                )
            else:
                improve_sentences.append(
                    "Highlighting specific accomplishments and project impact using these core technologies will further reinforce the candidate's profile."
                )

        what_could_improve = " ".join(improve_sentences)

        # -------------------------------------------------------------------
        # Formatted Complete Output
        # -------------------------------------------------------------------
        formatted_output = (
            f"Overall Fit: {predicted_class_name}\n\n"
            f"{alignment_summary}\n\n"
            f"Why this result:\n"
            f"{why_this_result}\n\n"
            f"What could improve the match:\n"
            f"{what_could_improve}"
        )

        return {
            "formatted": formatted_output,
            "overall_fit": predicted_class_name,
            "alignment_summary": alignment_summary,
            "why_this_result": why_this_result,
            "what_could_improve": what_could_improve,
        }

    def explain(
        self,
        raw_resume_text: str,
        raw_jd_text: str,
        feature_vector: Union[Dict[str, Any], pd.DataFrame, pd.Series, Any, List[float]],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Generate complete, structured XAI explanation for a single resume/JD pairing.

        Args:
            raw_resume_text: Unstructured resume text.
            raw_jd_text:     Unstructured job description text.
            feature_vector:  20-feature input for the pair.
            top_k:           Number of top positive/negative SHAP contributors.

        Returns:
            Dict conforming to the M2 XAI specification.
        """
        # 1. SHAP Model Prediction & Feature Contributions
        shap_explanation = self.matcher_explainer.explain_prediction(feature_vector, top_k=top_k)

        pred_class_id = shap_explanation["predicted_class_id"]
        pred_class_name = shap_explanation["predicted_class_name"]
        probabilities = shap_explanation["predicted_probabilities"]
        pos_contributors = shap_explanation["top_positive_contributors"]
        neg_contributors = shap_explanation["top_negative_contributors"]

        # 2. Extract Document Evidence and Categorize Requirements
        evidence_analysis = self.analyze_requirements_and_evidence(raw_resume_text, raw_jd_text)
        matched_reqs = evidence_analysis["matched_requirements"]
        unsupported_reqs = evidence_analysis["unsupported_requirements"]
        related_reqs = evidence_analysis["related_requirements"]
        evidence_items = evidence_analysis["evidence"]
        resume_dict = evidence_analysis["resume_dict"]
        jd_dict = evidence_analysis["jd_dict"]

        # 3. Generate Candidate-Facing Reasoning Explanation
        candidate_facing = self.synthesize_candidate_facing_explanation(
            predicted_class_name=pred_class_name,
            matched_reqs=matched_reqs,
            unsupported_reqs=unsupported_reqs,
            related_reqs=related_reqs,
            resume_dict=resume_dict,
            jd_dict=jd_dict,
        )

        # 4. Generate Actionable Feedback
        actionable_feedback = self.generate_actionable_feedback(
            unsupported_reqs=unsupported_reqs,
            related_reqs=related_reqs,
            resume_dict=resume_dict,
            predicted_class_name=pred_class_name,
        )

        # 5. Generate Uncertainty Notes
        uncertainty_notes = self.generate_uncertainty_notes(
            probabilities=probabilities,
            unsupported_reqs=unsupported_reqs,
            related_reqs=related_reqs,
            evidence_analysis=evidence_analysis,
        )

        # 6. Format Technical Model Contributions (SHAP)
        model_contributions = {
            "positive": [
                {
                    "feature": item["feature"],
                    "shap_value": item["shap_value"],
                    "direction": f"Pushed model toward '{pred_class_name}'",
                }
                for item in pos_contributors
            ],
            "negative": [
                {
                    "feature": item["feature"],
                    "shap_value": item["shap_value"],
                    "direction": f"Pushed model away from '{pred_class_name}'",
                }
                for item in neg_contributors
            ],
            "disclaimer": (
                "SHAP values reflect how each numerical feature contributes to the model's output "
                "logit/probability relative to the baseline. They are NOT causal effects, NOT hiring "
                "recommendations, and NOT raw textual evidence from the resume or job description."
            ),
        }

        return {
            "prediction": {
                "class_id": pred_class_id,
                "class_name": pred_class_name,
                "probabilities": probabilities,
            },
            "overall_explanation": candidate_facing["formatted"],
            "candidate_facing_breakdown": candidate_facing,
            "matched_requirements": matched_reqs,
            "unsupported_requirements": unsupported_reqs,
            "related_requirements": related_reqs,
            "evidence": evidence_items,
            "model_contributions": model_contributions,
            "actionable_feedback": actionable_feedback,
            "uncertainty_notes": uncertainty_notes,
        }


def explain_candidate_job_fit(
    raw_resume_text: str,
    raw_jd_text: str,
    feature_vector: Union[Dict[str, Any], pd.DataFrame, pd.Series, Any, List[float]],
    model_path: str = DEFAULT_MODEL_PATH,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Convenience functional API for generating evidence-based XAI explanations.

    Args:
        raw_resume_text: Raw resume string.
        raw_jd_text:     Raw job description string.
        feature_vector:  The 20-feature numerical vector for this pair.
        model_path:      Path to the trained LightGBM model artifact.
        top_k:           Number of top positive/negative contributors.

    Returns:
        Structured explanation dictionary conforming to M2 XAI specifications.
    """
    service = ExplanationService(model_path=model_path)
    return service.explain(
        raw_resume_text=raw_resume_text,
        raw_jd_text=raw_jd_text,
        feature_vector=feature_vector,
        top_k=top_k,
    )


# ---------------------------------------------------------------------------
# Validation Harness
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json

    print("=" * 70)
    print("XAI EXPLANATION SERVICE -- SELF-VALIDATION")
    print("=" * 70)

    # 1. Test sample with known features and texts
    sample_resume = """
    Professional Summary
    Senior Machine Learning Engineer with 5 years experience building NLP and deep learning models.
    
    Technical Skills
    Python, PyTorch, Scikit-Learn, Pandas, NumPy, Docker, Git, SQL
    
    Work Experience
    01/2020 - Present: Lead ML Engineer at TechCorp
    - Built deep learning neural network pipelines in PyTorch.
    - Deployed containerized models with Docker.
    
    Education
    Bachelor of Science in Computer Science, 2019
    """

    sample_jd = """
    Role: Senior AI / ML Developer
    Job Description:
    Seeking an experienced Senior ML Developer to build production neural networks.
    Requirements:
    - Python
    - TensorFlow
    - Docker
    - SQL
    """

    print("\n[STEP 1] Testing Service Initialization...")
    service = ExplanationService()
    print("[OK] ExplanationService initialized successfully.")

    print("\n[STEP 2] Creating 20-feature vector for sample pair...")
    feats = {
        "skill_match_score": 0.75,
        "matched_skill_count": 3.0,
        "missing_skill_count": 1.0,
        "candidate_skill_count": 8.0,
        "required_skill_count": 4.0,
        "skill_jaccard_similarity": 0.3333,
        "skill_coverage_ratio": 0.375,
        "semantic_similarity_overall": 0.65,
        "experience_entry_count": 1.0,
        "seniority_level_score": 4.0,
        "seniority_alignment": 1.0,
        "title_keyword_overlap": 0.5,
        "experience_tech_overlap_count": 2.0,
        "education_level_score": 3.0,
        "education_entry_count": 1.0,
        "has_stem_degree": 1.0,
        "project_count": 0.0,
        "project_tech_overlap_count": 0.0,
        "has_certifications": 0.0,
        "has_summary": 1.0,
    }
    print(f"[OK] Feature vector prepared ({len(feats)} features)")

    print("\n[STEP 3] Generating Structured XAI Explanation...")
    result = service.explain(
        raw_resume_text=sample_resume,
        raw_jd_text=sample_jd,
        feature_vector=feats,
        top_k=5,
    )

    print("\n[STEP 4] Validating Structured Keys...")
    expected_keys = [
        "prediction",
        "overall_explanation",
        "matched_requirements",
        "unsupported_requirements",
        "related_requirements",
        "evidence",
        "model_contributions",
        "actionable_feedback",
        "uncertainty_notes",
    ]
    for key in expected_keys:
        assert key in result, f"Missing key: {key}"
        print(f"  [OK] Key '{key}' present.")

    print("\n[STEP 5] Checking Related Skills Detection Logic (TensorFlow vs PyTorch)...")
    related = result["related_requirements"]
    print(f"  Found {len(related)} related requirement(s):")
    for r in related:
        print(f"    - {r['explanation']}")

    print("\n[STEP 6] Complete Output Preview (JSON):")
    print(json.dumps(result, indent=2))

    print("\n" + "=" * 70)
    print("ALL SERVICE VALIDATION CHECKS PASSED SUCCESSFULLY")
    print("=" * 70)
