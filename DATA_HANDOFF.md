# M1 → M2 Data Handoff

## 1. Project Overview

This document describes the data, NLP/parsing pipeline, matching foundation, feature engineering, and responsibilities handed off from M1 to M2.

The project is an **AI Resume Screener** that processes resumes and job descriptions, extracts structured information, matches candidates with jobs, ranks candidates, and eventually provides ML-based scoring and explainable results.

---

# 2. Team Responsibilities

## M1 — Data + NLP/Parsing

M1 is responsible for:

* Resume dataset collection and cleaning
* Job description dataset collection and cleaning
* Resume parsing
* Job description parsing
* Skill extraction
* Education extraction
* Experience extraction
* Project extraction

### Additional M2 Work Completed

The following matching foundation and feature engineering components have been completed:

* SBERT semantic matching
* Resume–JD cosine similarity
* Resume–JD matching foundation
* Basic similarity-based resume-to-job ranking
* Explicit skill matching
* Feature engineering (20 deterministic features)

### Matching Files Completed

```text
ai/matching/
├── embeddings.py
├── similarity.py
├── matcher.py
├── ranker.py
├── skill_matcher.py
└── feature_engineering.py
```

These modules provide the foundation for the remaining M2 matching and ML work.

---

# 3. M2 — Matching + ML + XAI

The official M2 responsibilities are:

* SBERT semantic matching
* Skill matching
* Feature engineering
* Experience/education/project/certification matching
* ML ranking model
* Candidate score
* Candidate ranking
* SHAP explanations
* Ranking evaluation

## M2 Work Completed

The following M2 components are **COMPLETED**:

1. **SBERT semantic matching**
2. **Cosine similarity**
3. **Resume–JD matching foundation**
4. **Basic similarity-based ranking**
5. **Explicit skill matching**
6. **Feature engineering**

Relevant implementation files:

* `ai/matching/embeddings.py`
* `ai/matching/similarity.py`
* `ai/matching/matcher.py`
* `ai/matching/ranker.py`
* `ai/matching/skill_matcher.py`
* `ai/matching/feature_engineering.py`

---

### 3.1 SBERT Semantic Matching

Implemented using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The model generates 384-dimensional embeddings for resume and job-description text.

File: `ai/matching/embeddings.py`

### 3.2 Cosine Similarity

Implemented resume-to-job semantic similarity using cosine similarity.

The similarity module supports:

* One-to-one similarity
* One-to-many similarity
* Similarity matrices

File: `ai/matching/similarity.py`

### 3.3 Resume–JD Matching Foundation

The matcher combines relevant resume and job fields into structured text representations, generates embeddings, and produces a semantic similarity score.

File: `ai/matching/matcher.py`

### 3.4 Basic Similarity-Based Ranking

A resume can be compared against multiple jobs and ranked according to semantic similarity.

* Embeds candidate and job batch
* Calculates cosine similarity scores
* Sorts jobs by similarity
* Assigns ranking positions with `top_k` support

This is **basic similarity-based ranking only**. It is **not** the final ML ranking model.

File: `ai/matching/ranker.py`

### 3.5 Explicit Skill Matching

Implemented dedicated, deterministic matching between candidate skills and job required skills:

* Reads resume skills primarily from `extracted_skills`, falling back to `skills` safely
* Reads job skills from `required_skills` (supporting list or string-encoded list via safe `ast.literal_eval`)
* Normalizes skill names (case-insensitive, whitespace-trimmed, deduplicated)
* Calculates explicit overlap metrics:
  * Matched skills list
  * Missing skills list
  * Overlap count
  * Skill match score (ratio of matched skills to required skills)

File: `ai/matching/skill_matcher.py`

### 3.6 Feature Engineering

Implemented a deterministic feature engineering module that extracts a structured numerical feature dictionary for any candidate resume–job description pair. This module prepares the tabular features that the upcoming M2 ML ranking model will consume.

The implementation provides exactly these **20 deterministic features**:

* `skill_match_score`
* `matched_skill_count`
* `missing_skill_count`
* `candidate_skill_count`
* `required_skill_count`
* `skill_jaccard_similarity`
* `skill_coverage_ratio`
* `semantic_similarity_overall`
* `experience_entry_count`
* `seniority_level_score`
* `seniority_alignment`
* `title_keyword_overlap`
* `experience_tech_overlap_count`
* `education_level_score`
* `education_entry_count`
* `has_stem_degree`
* `project_count`
* `project_tech_overlap_count`
* `has_certifications`
* `has_summary`

File: `ai/matching/feature_engineering.py`

---

# 4. Remaining M2 Work

The following M2 work is still pending:

## 4.1 Experience / Education / Project / Certification Matching
Experience/education/project/certification matching beyond the current engineered features, if required.

## 4.2 ML Ranking Model
Build and train the machine-learning ranking/scoring model using the 20 engineered features. The model will improve upon the current basic similarity-based ranking.

## 4.3 Final Candidate Scoring
Develop the final candidate/job-fit score using the ML model and engineered features. The existing `similarity_score` is **not** the final candidate score.

## 4.4 Advanced Candidate Ranking
Implement the final candidate ranking pipeline using the ML-based candidate scores. The current `ranker.py` provides only the initial similarity-based ranking foundation.

## 4.5 SHAP/XAI Explanations
Implement Explainable AI using SHAP for the ML ranking/scoring model. The explanations should help show why a candidate received a particular score or ranking.

## 4.6 Ranking Evaluation
Evaluate the final ranking system using appropriate evaluation metrics and validation methods.

---

# 5. M3 — Full Stack + Generative AI

M3 is responsible for the application layer and generative-AI functionality.

Responsibilities:

* React frontend
* FastAPI backend
* PostgreSQL
* Applicant dashboard
* Recruiter dashboard
* Resume upload
* Gemini API integration
* Resume improvement suggestions
* Best-role recommendation
* AI interview questions
* Recruiter feedback system
* Connect M1 + M2 modules

M3 should integrate the completed M1 data/parsing pipeline and M2 matching/ML pipeline into the final application.

---

# 6. Current Data Pipeline

The current M1 pipeline is:

```text
Raw Resume Dataset
        ↓
Resume Cleaning
        ↓
Resume Parsing
        ↓
Skill Extraction
        ↓
Section Extraction
        ↓
Structured Resume Data
```

For job descriptions:

```text
Raw Job Dataset
        ↓
Job Cleaning
        ↓
Job Description Parsing
        ↓
Structured Job Data
```

The matching foundation and feature engineering pipeline:

```text
Structured Resume + Structured Job
        ↓
Explicit Skill Matching (skill_matcher.py)
        ↓
SBERT Embeddings & Cosine Similarity (embeddings.py, similarity.py, matcher.py)
        ↓
Feature Vector Generation: 20 Features (feature_engineering.py)
        ↓
Basic Similarity-Based Ranking (ranker.py)
```

The overall project pipeline flow:

```text
M1 parsing/extraction
        ↓
M2 semantic matching
        ↓
M2 skill matching
        ↓
M2 feature engineering
        ↓
M2 ML ranking/scoring
        ↓
M2 SHAP/XAI
        ↓
M3 backend/frontend/generative AI integration
```

---

# 7. Dataset Information

## Resume Dataset

Dataset:

```text
datasetmaster/resumes
```

Platform:

```text
Hugging Face
```

Dataset name:

```text
Master Resumes
```

Approximate raw records:

```text
4,817
```

Final cleaned records:

```text
4,777
```

The cleaned resume dataset is stored at:

```text
data/processed/resumes_cleaned.jsonl
```

Parsed resumes:

```text
data/processed/resumes_parsed.jsonl
```

Resumes with extracted skills:

```text
data/processed/resumes_with_skills.jsonl
```

Structured resumes:

```text
data/processed/resumes_structured.jsonl
```

---

## Job Description Dataset

Dataset:

```text
batuhanmtl/job-skill-set
```

Platform:

```text
Hugging Face
```

Raw records:

```text
1,167
```

The dataset contains fields including:

```text
job_id
category
job_title
job_description
job_skill_set
```

Cleaned job descriptions:

```text
data/processed/jobs_cleaned.jsonl
```

Parsed job descriptions:

```text
data/processed/jobs_parsed.jsonl
```

---

# 8. Resume Processing Results

Resume cleaning resulted in:

```text
Raw records:              4,817
Duplicate records removed:   40
Final cleaned records:    4,777
```

Privacy-related validation confirmed:

```text
Name fields:       0
Email fields:      0
Phone fields:      0
Unknown occurrences: 0
```

---

# 9. Resume Parsing Results

Parsed resume records:

```text
4,777
```

The parser extracts:

```text
location
summary
experience
education
skills
projects
certifications
```

---

# 10. Skill Extraction Results

Resume records processed:

```text
4,777
```

Records with extracted skills:

```text
4,769
```

Records without extracted skills:

```text
8
```

Unique skills detected:

```text
46
```

The extracted skills are stored in:

```text
data/processed/resumes_with_skills.jsonl
```

---

# 11. Structured Resume Extraction

The structured resume pipeline normalizes:

```text
education
experience
projects
```

Validation results:

```text
Records:               4,777
Missing education:         3
Missing experience:       0
Missing projects:        86
Valid education lists: 4,777
Valid experience lists: 4,777
Valid project lists:    4,777
```

---

# 12. Job Processing Results

Raw job records:

```text
1,167
```

Duplicate rows:

```text
0
```

Missing values:

```text
0
```

Duplicate job IDs:

```text
0
```

Unique categories:

```text
5
```

Unique job titles:

```text
723
```

The cleaned dataset contains:

```text
1,167
```

valid job records.

---

# 13. Matching Module Details

## `ai/matching/embeddings.py`

Provides:

* SBERT model loading
* Single-text embedding generation
* Batch embedding generation
* Normalized embeddings

Model:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Embedding dimension:

```text
384
```

---

## `ai/matching/similarity.py`

Provides:

* One-to-one cosine similarity
* One-to-many similarity
* Similarity matrix calculation

---

## `ai/matching/matcher.py`

Provides:

* Resume text construction
* Job text construction
* Resume embedding
* Job embedding
* Resume-to-job matching

The matching result includes:

```text
similarity_score
resume_id
job_id
job_title
```

---

## `ai/matching/ranker.py`

Provides the current basic ranking pipeline:

* Embeds one resume
* Embeds multiple jobs in batches
* Calculates similarity scores
* Sorts jobs by similarity
* Assigns ranking positions
* Supports `top_k`

The output includes:

```text
rank
similarity_score
job_id
job_title
```

This module is the **initial similarity-based ranking foundation** and does not yet implement the final ML ranking system.

---

## `ai/matching/skill_matcher.py`

Provides dedicated explicit skill matching between candidate resumes and job descriptions:

* Reads resume skills (`extracted_skills` with fallback to `skills`)
* Reads job skills (`required_skills` list or string-encoded list via safe `ast.literal_eval`)
* Normalizes skill tokens (lowercase, stripped, deduplicated)
* Calculates overlap metrics:
  * `matched_skills`
  * `missing_skills`
  * `matched_skill_count`
  * `skill_match_score`

---

## `ai/matching/feature_engineering.py`

Provides deterministic feature extraction for tabular ML modeling:

* Integrates `skill_matcher.py` for skill overlap metrics
* Integrates `matcher.py` / `similarity.py` for semantic similarity
* Extracts structured signals from experience, education, projects, and certifications
* Implements domain stop-word filtering for title keyword overlap
* Returns a dictionary of exactly 20 numerical features with strict numeric types (int/float)

---

# 14. Important Scope Boundary

The following distinction must be maintained:

### Completed (M1 + M2 Foundation)

```text
SBERT semantic matching
Cosine similarity
Resume–JD matching foundation
Basic similarity-based ranking
Explicit skill matching
Feature engineering (20 deterministic features)
```

### Remaining M2 Work (Not yet completed)

```text
Experience/education/project/certification matching beyond the current engineered features, if required
ML ranking model
Final candidate scoring
Advanced candidate ranking
SHAP/XAI explanations
Ranking evaluation
```

Therefore, the current system should **not** be described as having completed the final ML-based candidate ranking, final scoring, or SHAP/XAI pipeline.

---

# 15. Repository Structure

Relevant project structure:

```text
ai-resume-screener/
│
├── ai/
│   ├── generative/
│   ├── matching/
│   │   ├── embeddings.py
│   │   ├── feature_engineering.py
│   │   ├── matcher.py
│   │   ├── ranker.py
│   │   ├── similarity.py
│   │   └── skill_matcher.py
│   │
│   └── parsing/
│       ├── resume_parser.py
│       ├── job_parser.py
│       ├── skill_extractor.py
│       └── section_extractor.py
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── resumes_cleaned.jsonl
│       ├── resumes_parsed.jsonl
│       ├── resumes_with_skills.jsonl
│       ├── resumes_structured.jsonl
│       ├── jobs_cleaned.jsonl
│       └── jobs_parsed.jsonl
│
├── DATA_HANDOFF.md
└── README.md
```

---

# 16. Git and Data Handling

The M1 branch is:

```text
m1-data-nlp
```

The matching foundation was committed in:

```text
4810bce Add resume job matching and ranking
```

The explicit skill matching and feature engineering modules were committed in:

```text
180f3b2 Add skill matching and feature engineering
```

Raw datasets under:

```text
data/raw/
```

are intentionally **not committed to GitHub**.

They should remain ignored/untracked because they are local raw data and some raw dataset directories are themselves Git repositories.

Processed datasets and source-code files required for the project pipeline are maintained separately according to the repository's Git configuration.

---

# 17. Handoff Summary

### Overall Project Pipeline & Status Summary

```text
M1 parsing/extraction
        ↓
M2 semantic matching
        ↓
M2 skill matching
        ↓
M2 feature engineering
        ↓
M2 ML ranking/scoring
        ↓
M2 SHAP/XAI
        ↓
M3 backend/frontend/generative AI integration
```

### Completed Work

```text
Dataset collection
        ↓
Data cleaning
        ↓
Resume parsing
        ↓
Job parsing
        ↓
Skill extraction
        ↓
Education extraction
        ↓
Experience extraction
        ↓
Project extraction
        ↓
Structured resume data
        ↓
SBERT semantic matching
        ↓
Cosine similarity
        ↓
Resume–JD matching foundation
        ↓
Basic similarity-based ranking
        ↓
Explicit skill matching
        ↓
Feature engineering (20 deterministic features)
```

### Remaining M2 Work

```text
Experience/education/project/certification matching beyond current features (if required)
        ↓
ML ranking model
        ↓
Final candidate scoring
        ↓
Advanced candidate ranking
        ↓
SHAP/XAI explanations
        ↓
Ranking evaluation
```

### M3 integrates the completed system

```text
M1 Data + NLP
       +
M2 Matching + ML + XAI
       ↓
FastAPI Backend
       ↓
PostgreSQL
       ↓
React Frontend
       ↓
Applicant + Recruiter Dashboards
       ↓
Gemini Generative AI Features
```

This document should be updated as additional M2 and M3 components are completed.
