# M1 → M2 Data Handoff

## 1. Project Overview

This document describes the data, NLP/parsing pipeline, matching foundation, and responsibilities handed off from M1 to M2.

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

### Additional M2 Work Completed by M1

As an additional contribution to M2, M1 has completed the **SBERT-based matching foundation**:

* SBERT semantic matching
* Resume–JD cosine similarity
* Resume–JD matching foundation
* Basic similarity-based resume-to-job ranking

### Matching Files Completed by M1

```text
ai/matching/
├── embeddings.py
├── similarity.py
├── matcher.py
└── ranker.py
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

## M2 Work Already Completed by M1

The following M2-related work has already been implemented by M1:

### 3.1 SBERT Semantic Matching

Implemented using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The model generates 384-dimensional embeddings for resume and job-description text.

### 3.2 Cosine Similarity

Implemented resume-to-job semantic similarity using cosine similarity.

The similarity module supports:

* One-to-one similarity
* One-to-many similarity
* Similarity matrices

### 3.3 Resume–JD Matching

The matcher combines relevant resume and job fields into text and generates a semantic similarity score.

### 3.4 Basic Similarity-Based Ranking

A resume can be compared against multiple jobs and ranked according to semantic similarity.

This is **basic similarity-based ranking only**.

It is **not** the final ML ranking model.

---

# 4. Remaining M2 Work

The following M2 work is still pending:

## 4.1 Skill Matching

Implement explicit matching between:

* Resume extracted skills
* Job required skills

This should go beyond simply including skills in the SBERT text.

Possible outputs include:

* Matched skills
* Missing skills
* Skill overlap
* Skill-match score

---

## 4.2 Feature Engineering

Create structured features for the ML ranking model.

Potential features include:

* Semantic similarity score
* Skill-match score
* Experience match
* Education match
* Project match
* Certification match
* Other relevant resume–job compatibility features

---

## 4.3 Experience / Education / Project / Certification Matching

Implement structured comparison between resume information and job requirements.

This includes:

* Experience matching
* Education matching
* Project relevance matching
* Certification matching

These features should contribute to the final candidate score/ranking.

---

## 4.4 ML Ranking Model

Build and train the machine-learning ranking/scoring model using the engineered features.

The model should improve upon the current basic similarity-based ranking.

---

## 4.5 Final Candidate Score

Develop the final candidate/job-fit score using the ML model and engineered features.

The existing `similarity_score` is **not** the final candidate score.

---

## 4.6 Advanced Candidate Ranking

Implement the final candidate ranking pipeline using the ML-based candidate scores.

The current `ranker.py` provides only the initial similarity-based ranking foundation.

---

## 4.7 SHAP Explanations

Implement Explainable AI using SHAP for the ML ranking/scoring model.

The explanations should help show why a candidate received a particular score or ranking.

---

## 4.8 Ranking Evaluation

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

The additional M2 matching foundation is:

```text
Structured Resume
        ↓
Resume Text Construction
        ↓
SBERT Embedding
        ↓
        ┐
        │ Cosine Similarity
        │
Job Text Construction
        ↓
SBERT Embedding
        ↓
Resume–JD Similarity
        ↓
Basic Similarity-Based Ranking
```

The planned complete M2 pipeline is:

```text
Resume + Job Description
        ↓
Skill Matching
        ↓
Feature Engineering
        ↓
Experience Matching
        ↓
Education Matching
        ↓
Project Matching
        ↓
Certification Matching
        ↓
ML Ranking Model
        ↓
Final Candidate Score
        ↓
Advanced Candidate Ranking
        ↓
SHAP Explanation
        ↓
Ranking Evaluation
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

# 14. Important Scope Boundary

The following distinction must be maintained:

### Already completed by M1

```text
SBERT semantic matching
Cosine similarity
Resume–JD matching foundation
Basic similarity-based ranking
```

### Not yet completed

```text
Dedicated skill matching
Feature engineering
Experience matching
Education matching
Project matching
Certification matching
ML ranking model
Final candidate score
Advanced candidate ranking
SHAP explanations
Ranking evaluation
```

Therefore, the current system should **not** be described as having completed the final ML-based candidate ranking or XAI pipeline.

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
│   │   ├── matcher.py
│   │   ├── ranker.py
│   │   └── similarity.py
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

Raw datasets under:

```text
data/raw/
```

are intentionally **not committed to GitHub**.

They should remain ignored/untracked because they are local raw data and some raw dataset directories are themselves Git repositories.

Processed datasets and source-code files required for the project pipeline are maintained separately according to the repository's Git configuration.

---

# 17. Handoff Summary

### M1 has completed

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
Resume–JD matching
        ↓
Basic similarity-based ranking
```

### M2 continues from here

```text
Skill matching
        ↓
Feature engineering
        ↓
Experience/Education/Project/Certification matching
        ↓
ML ranking model
        ↓
Final candidate score
        ↓
Advanced candidate ranking
        ↓
SHAP explanations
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

