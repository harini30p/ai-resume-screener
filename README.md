# AI-Based Resume Screening and Job Recommendation System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19.2-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-8.3-646CFF?logo=vite&logoColor=white)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-ORM-red)
![Sentence-Transformers](https://img.shields.io/badge/SBERT-all--MiniLM--L6--v2-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-Classifier-brightgreen)
![Gemini](https://img.shields.io/badge/Google%20Gemini-GenAI-4285F4?logo=google&logoColor=white)

An AI-powered recruitment assistance system that automates resume screening and helps recruiters and candidates evaluate job-resume alignment using Natural Language Processing (NLP), Sentence-BERT (SBERT) semantic similarity, explicit skill matching, Machine Learning (LightGBM), and Google Gemini generative AI insights.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Folder Structure](#project-folder-structure)
- [Working Methodology](#working-methodology)
- [Resume Processing Workflow](#resume-processing-workflow)
- [NLP and Text Extraction](#nlp-and-text-extraction)
- [Skill Extraction and Matching](#skill-extraction-and-matching)
- [Machine Learning Implementation](#machine-learning-implementation)
- [Semantic Similarity and Candidate Ranking](#semantic-similarity-and-candidate-ranking)
- [Job Recommendation Process](#job-recommendation-process)
- [API Endpoints](#api-endpoints)
- [Installation and Setup](#installation-and-setup)
- [Environment Variables and Configuration](#environment-variables-and-configuration)
- [Running the Backend](#running-the-backend)
- [Running the Frontend](#running-the-frontend)
- [How to Use the Application](#how-to-use-the-application)
- [Sample Workflow](#sample-workflow)
- [Screenshots](#screenshots)
- [Dataset and References](#dataset-and-references)
- [Future Enhancements](#future-enhancements)
- [Contributors](#contributors)

---

## Project Overview

The **AI-Based Resume Screening and Job Recommendation System** is a full-stack web application designed to streamline the recruitment and candidate evaluation process. It bridges unstructured candidate resumes (PDF/DOCX) and structured job descriptions using a multi-stage AI pipeline:

1. **Resume Processing and Information Extraction**: Extracts raw text from PDF and DOCX resumes, normalizes sections, and identifies explicit technical skills using NLP.
2. **Semantic Similarity, Candidate Matching, and Machine Learning Classification**: Computes dense semantic embeddings using Sentence-BERT (`sentence-transformers/all-MiniLM-L6-v2`), calculates cosine similarity, performs explicit skill overlap analysis, engineers 20 deterministic tabular features, and supports a trained LightGBM multi-class classifier (`No Fit`, `Potential Fit`, `Good Fit`).
3. **Full-Stack Application and Generative AI Recommendations**: Provides a FastAPI REST backend, SQLAlchemy database persistence (PostgreSQL with SQLite fallback), a React + Vite interactive dashboard, and Google Gemini-powered candidate intelligence (resume improvement suggestions, recommended job roles, and tailored interview practice questions).

---

## Problem Statement

Manual resume screening is time-consuming, inconsistent, and prone to keyword-matching bias. Traditional Applicant Tracking Systems (ATS) often rely on exact keyword lookups, causing qualified candidates who use different terminology to be overlooked while surfacing resumes with superficial keyword stuffing. Recruiters need an automated, transparent, and semantically aware system that can parse diverse resume formats, evaluate contextual alignment with job descriptions, highlight matched and missing skills, and rank job-candidate pairs efficiently.

---

## Objectives

- Automate the extraction and structured parsing of candidate resumes from PDF and DOCX files.
- Implement semantic similarity scoring between resumes and job descriptions using pre-trained transformer embeddings (SBERT).
- Perform explicit skill extraction and matching to identify both matched skills and skill gaps.
- Engineer deterministic, interpretable tabular features combining skill, semantic, experience, education, and project signals.
- Train and evaluate a LightGBM multi-class fit classifier (`No Fit`, `Potential Fit`, `Good Fit`) on vectorized resume-job pairs.
- Provide a full-stack web interface for managing resumes, job postings, screening evaluations, recruiter feedback, analytics dashboards, and Gemini-powered career insights.

---

## Key Features

- **Resume Upload & Parsing**: Upload `.pdf` and `.docx` resumes with automatic text extraction (`PyMuPDF` / `python-docx`), section normalization, and skill extraction.
- **Job Posting Management**: Create, list, filter by category, and inspect job descriptions with required skills.
- **Semantic Similarity & Skill Matching**: Compute SBERT (`all-MiniLM-L6-v2`, 384-dimensional) cosine similarity alongside explicit skill match scores, matched skills, and missing skills.
- **20-Feature Tabular Vectorization**: Deterministically compute 20 numerical features per resume-job pair for interpretable evaluation and ML classification.
- **Job Recommendation & Ranking**: Rank all active job postings for a given candidate resume based on semantic similarity.
- **Recruiter Feedback**: Submit 1–5 star ratings and qualitative review notes for candidate-job pairs.
- **Analytics Dashboards**: View aggregate applicant and recruiter pipeline metrics.
- **Generative AI Insights (Google Gemini)**:
  - **Resume Improvement Suggestions**: ATS readability feedback, key strengths, bullet-point revisions, and skill gap advice.
  - **Recommended Job Roles**: Tailored role recommendations and career trajectory pathways based on actual resume content.
  - **Tailored Interview Practice Questions**: Technical, behavioral (STAR), and situational questions customized to a candidate's resume and target job.
  - **Insight Persistence**: Generated insights are stored in the `ai_insights` database table for fast retrieval without redundant API calls.

---

## System Architecture

```
+-----------------------------------------------------------------------+
|                        Frontend (React + Vite)                        |
|  DashboardView | ResumesView | JobsView | MatchingView | GenAIView    |
+-----------------------------------+-----------------------------------+
                                    | HTTP / JSON (REST API: /api/v1)
                                    v
+-----------------------------------------------------------------------+
|                       Backend (FastAPI + Uvicorn)                     |
|  Routers: resumes | jobs | matching | feedback | dashboard | genai    |
|  Services: resume_service | job_service | matching_service | gemini   |
+-------------------+-------------------------------+-------------------+
                    |                               |
                    v                               v
+-----------------------------------+   +-------------------------------+
|        AI & ML Pipeline           |   |    Database (SQLAlchemy)      |
|  - NLP & Parsing: ai/parsing/     |   |  - PostgreSQL (via DATABASE_  |
|  - Matching & ML: ai/matching/    |   |    URL) or SQLite fallback    |
|        Cosine Sim, 20 Features,   |   |  - Tables: resumes, jobs,     |
|        LightGBM Classifier)       |   |    screening_results,         |
|  - GenAI: google-genai SDK        |   |    recruiter_feedback,        |
|           (Gemini API)            |   |    ai_insights                |
+-----------------------------------+   +-------------------------------+
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, Vite 8, CSS3, Fetch API (`frontend/src/api.js`) |
| **Backend** | Python 3.10+, FastAPI, Uvicorn, Pydantic |
| **Database & ORM** | SQLAlchemy, Alembic, PostgreSQL (`psycopg2-binary`), SQLite (local fallback) |
| **NLP & Document Parsing** | PyMuPDF (`fitz`), `python-docx`, spaCy, custom rule/dictionary extractors |
| **Semantic Embeddings & ML** | `sentence-transformers` (`all-MiniLM-L6-v2`), `scikit-learn`, LightGBM (`joblib`), Pandas, NumPy |
| **Generative AI** | Google Gemini API via official `google-genai` SDK |
| **Configuration** | `python-dotenv` |

---

## Project Folder Structure

```text
ai-resume-screener-full/
├── ai/
│   ├── matching/
│   │   ├── embeddings.py          # SBERT model loading, caching & vector generation
│   │   ├── feature_engineering.py # 20 deterministic tabular features
│   │   ├── matcher.py             # Resume/job text formatting & cosine similarity
│   │   ├── ranker.py              # Similarity-based job ranking for resumes
│   │   ├── similarity.py          # Cosine similarity & batch similarity utilities
│   │   ├── skill_matcher.py       # Explicit skill overlap & missing skill detection
│   │   ├── train_model.py         # LightGBM multi-class training & evaluation pipeline
│   │   └── vectorize_dataset.py   # Dataset vectorization to Parquet cache
│   └── parsing/
│       ├── job_parser.py          # Job description parsing
│       ├── raw_text_adapter.py    # Raw text adaptation utilities
│       ├── resume_parser.py       # Structured resume parsing
│       ├── section_extractor.py   # Experience, education, and project normalization
│       └── skill_extractor.py     # Explicit skill extraction from text
├── backend/
│   ├── main.py                    # FastAPI app initialization, CORS, lifespan, routers
│   ├── dependencies.py            # Shared FastAPI dependencies
│   ├── routers/
│   │   ├── dashboard.py           # Applicant & recruiter analytics endpoints
│   │   ├── feedback.py            # Recruiter feedback submission & retrieval
│   │   ├── genai.py               # Gemini AI insights endpoints
│   │   ├── jobs.py                # Job posting CRUD endpoints
│   │   ├── matching.py            # Candidate screening & job ranking endpoints
│   │   └── resumes.py             # Resume upload & retrieval endpoints
│   └── services/
│       ├── gemini_service.py      # Google Gemini API integration
│       ├── job_service.py         # Job business logic
│       ├── matching_service.py    # Semantic matching, skill overlap & DB persistence
│       └── resume_service.py      # PDF/DOCX extraction & NLP resume parsing
├── database/
│   ├── connection.py              # SQLAlchemy engine & session management
│   ├── models.py                  # ORM models (Resume, Job, ScreeningResult, etc.)
│   ├── schemas.py                 # Pydantic request/response schemas
│   └── seed.py                    # Database seeding utilities
├── frontend/
│   ├── package.json               # React + Vite dependencies and scripts
│   ├── .env.example               # Frontend environment variable template
│   └── src/
│       ├── App.jsx                # Main application shell & view routing
│       ├── api.js                 # Backend API client
│       └── components/            # DashboardView, ResumesView, JobsView, MatchingView, GenAIView, Header, Sidebar
├── models/
│   ├── lightgbm_matcher.joblib    # Trained LightGBM classifier artifact
│   └── training_metadata.json     # Model hyperparameters, features & evaluation metrics
├── data/
│   └── raw/resumes/               # Raw resume dataset files
├── docs/
│   └── m2_datacontract.md         # Matching & feature data contract documentation
├── .env.example                   # Backend environment variable template
├── requirements.txt               # Python dependencies
└── tests_phase4.py                # Phase 4 test suite
```

---

## Working Methodology

1. **Ingestion**: A user uploads a resume (PDF or DOCX) via the frontend or `/api/v1/resumes/upload`.
2. **Resume Processing and Information Extraction**: The backend extracts raw text using PyMuPDF or `python-docx`, extracts explicit skills, normalizes sections (`experience`, `education`, `projects`), and stores both `raw_text` and `parsed_data` in the database.
3. **Job Creation**: Recruiters create job postings with a title, category, description, and required skills.
4. **Semantic Similarity and Candidate Matching**:
   - Both the resume and job description are formatted into structured text representations.
   - SBERT (`all-MiniLM-L6-v2`) generates 384-dimensional normalized embeddings for both texts, and cosine similarity is computed.
   - Explicit skill matching compares candidate skills against required job skills to compute `skill_match_score`, `matched_skills`, and `missing_skills`.
   - 20 tabular features are engineered for the resume-job pair.
   - Results are persisted in the `screening_results` table.
5. **Ranking & Recommendation**: For a given resume, all active jobs can be ranked by semantic similarity score.
6. **Feedback & GenAI**: Recruiters can submit ratings/notes, and users can request Gemini-powered resume improvements, role recommendations, or interview practice questions.

---

## Resume Processing Workflow

1. **File Validation**: Accepts `.pdf` and `.docx` uploads.
2. **Text Extraction**:
   - PDF files are read page-by-page using `PyMuPDF` (`fitz`).
   - DOCX files are read across paragraphs and tables using `python-docx`.
3. **Structured Adaptation**: `parse_raw_resume_text()` in `backend/services/resume_service.py` extracts skills via `ai.parsing.skill_extractor.extract_skills()`, builds a summary snippet from the top lines, runs `ai.parsing.resume_parser.parse_resume()`, and normalizes sections via `ai.parsing.section_extractor.extract_sections()`.
4. **Persistence**: The parsed JSON and raw text are saved to the `resumes` table.

---

## NLP and Text Extraction

- **Document Parsing**: `PyMuPDF` (`fitz`) for PDFs and `python-docx` for Word documents.
- **Section Extraction**: `ai/parsing/section_extractor.py` normalizes `education`, `experience`, and `projects` sections.
- **Skill Extraction**: `ai/parsing/skill_extractor.py` identifies explicit technical skills from raw resume text.
- **Text Formatting for Embeddings**: `ai/matching/matcher.py` converts structured resume fields (summary, skills, experience, education, projects) and job fields (title, category, description, required skills) into clean text strings for SBERT encoding.

---

## Skill Extraction and Matching

Implemented in `ai/matching/skill_matcher.py` and invoked by `backend/services/matching_service.py`:

- Compares candidate skills (from parsed `skills` and `extracted_skills`) against `required_skills` of a job posting.
- Produces:
  - `skill_match_score`: Normalized overlap score between candidate skills and job requirements.
  - `matched_skills`: List of required skills found in the candidate's profile.
  - `missing_skills`: List of required skills not found in the candidate's profile.

---

## Machine Learning Implementation

The repository includes a trained **LightGBM multi-class classifier** (`models/lightgbm_matcher.joblib`) trained via `ai/matching/train_model.py` on vectorized resume-job pairs (`train_samples`: 68,014, `val_samples`: 12,003, `test_samples`: 13,716).

- **Model Type**: `LGBMClassifier` (`objective="multiclass"`, `num_class=3`, `class_weight="balanced"`, `n_estimators=100`, `learning_rate=0.1`, `random_state=42`).
- **Target Classes**:
  - `0`: `No Fit`
  - `1`: `Potential Fit`
  - `2`: `Good Fit`
- **20 Engineered Features** (`ai/matching/feature_engineering.py`):
  - Skill signals: `skill_match_score`, `matched_skill_count`, `missing_skill_count`, `candidate_skill_count`, `required_skill_count`, `skill_jaccard_similarity`, `skill_coverage_ratio`
  - Semantic signal: `semantic_similarity_overall`
  - Experience signals: `experience_entry_count`, `seniority_level_score`, `seniority_alignment`, `title_keyword_overlap`, `experience_tech_overlap_count`
  - Education signals: `education_level_score`, `education_entry_count`, `has_stem_degree`
  - Project & profile signals: `project_count`, `project_tech_overlap_count`, `has_certifications`, `has_summary`

> **Note**: The system does **not** predict a candidate's probability of getting hired. The ML model classifies candidate-job fit into `No Fit`, `Potential Fit`, or `Good Fit` based on resume-job alignment features, while the live FastAPI matching service (`backend/services/matching_service.py`) computes SBERT semantic similarity, explicit skill matching, and the 20 tabular features.

---

## Semantic Similarity and Candidate Ranking

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors, L2-normalized).
- **Caching**: `ai/matching/embeddings.py` caches the loaded `SentenceTransformer` model in memory (`_MODEL_CACHE`) to avoid redundant weight loading across requests.
- **Similarity Metric**: Cosine similarity (`ai/matching/similarity.py`) between the normalized resume embedding and job embedding.
- **Screening**: `POST /api/v1/matching/screen-candidate` evaluates a resume against a job and persists the `similarity_score`, `skill_match_score`, `matched_skills`, `missing_skills`, and `feature_vector` to `screening_results`.

---

## Job Recommendation Process

1. **Deterministic Ranking (`POST /api/v1/matching/rank-jobs-for-resume`)**:
   - Loads the target resume and all active job postings from the database.
   - Uses `ai/matching/ranker.py` (`rank_jobs_for_resume`) to compute SBERT semantic similarity against each job and return jobs sorted by descending similarity score (optionally limited by `top_k`).
2. **Generative AI Role Recommendations (`POST /api/v1/genai/recommended-roles`)**:
   - Uses Google Gemini (`backend/services/gemini_service.py`) to analyze the candidate's actual resume content and suggest tailored job roles, match rationales, and career trajectory pathways, prioritizing active platform vacancies where relevant.

---

## API Endpoints

Interactive Swagger/OpenAPI documentation is available at `http://127.0.0.1:8000/docs` when the backend is running.

### Health & Core
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Operational health check (`{"status": "ok"}`) |

### Resumes (`/api/v1/resumes`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/v1/resumes/upload` | Upload a candidate resume (`.pdf` or `.docx`), extract text, parse sections & skills |
| `GET` | `/api/v1/resumes` | List uploaded candidate resumes with pagination |
| `GET` | `/api/v1/resumes/{resume_id}` | Retrieve parsed candidate resume details |

### Jobs (`/api/v1/jobs`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/v1/jobs` | Create a new job posting |
| `GET` | `/api/v1/jobs` | List available job postings (supports category filtering) |
| `GET` | `/api/v1/jobs/{job_id}` | Retrieve detailed job description and required skills |

### Matching & Screening (`/api/v1/matching`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/v1/matching/screen-candidate` | Compute SBERT similarity, skill match, and 20-feature vector; persist result |
| `POST` | `/api/v1/matching/rank-jobs-for-resume` | Rank active job postings for a given resume |

### Recruiter Feedback (`/api/v1/feedback`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/v1/feedback/submit` | Submit recruiter rating (1–5) and review notes |
| `GET` | `/api/v1/feedback/job/{job_id}` | Retrieve feedback records for a specific job |

### Analytics Dashboards (`/api/v1/dashboard`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/dashboard/applicant-stats` | Aggregate metrics for applicants |
| `GET` | `/api/v1/dashboard/recruiter-stats` | Aggregate hiring pipeline metrics for recruiters |

### Generative AI (`/api/v1/genai`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/v1/genai/resume-improvements` | Generate ATS readability feedback, strengths, and bullet-point revisions |
| `POST` | `/api/v1/genai/recommended-roles` | Generate tailored role recommendations and career pathways |
| `POST` | `/api/v1/genai/interview-questions` | Generate tailored technical, behavioral, and situational interview questions |
| `GET` | `/api/v1/genai/insights/{resume_id}` | Retrieve previously stored AI insights (optional `job_id` query param) |

---

## Installation and Setup

### Prerequisites

- **Python**: 3.10 or higher
- **Node.js & npm**: Node.js 18+ (for the React + Vite frontend)
- **Git**: For cloning the repository

### 1. Clone the Repository (Windows PowerShell)

```powershell
git clone https://github.com/<your-username>/ai-resume-screener-full.git
cd ai-resume-screener-full
```

### 2. Backend Setup (Windows PowerShell)

Create and activate a Python virtual environment, then install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note**: If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` and retry activating `venv`.

### 3. Frontend Setup (Windows PowerShell)

```powershell
cd frontend
npm install
cd ..
```

---

## Environment Variables and Configuration

### Backend (`.env`)

Copy `.env.example` to `.env` in the project root:

```powershell
Copy-Item .env.example .env
```

Edit `.env` with your configuration:

```env
# Database connection (falls back to local SQLite ./resume_screener.db if omitted or empty)
DATABASE_URL=

# Google Gemini API Configuration (required for /api/v1/genai/* endpoints)
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash

# Security key
SECRET_KEY=your_secret_key_here
```

> **Optional**: You may also set `FRONTEND_URL` (comma-separated origins) in `.env` to customize CORS. By default, `http://localhost:3000`, `http://localhost:5173`, `http://127.0.0.1:3000`, and `http://127.0.0.1:5173` are allowed.

### Frontend (`frontend/.env`)

Copy `frontend/.env.example` to `frontend/.env`:

```powershell
Copy-Item frontend\.env.example frontend\.env
```

Default content:

```env
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

---

## Running the Backend

From the project root with the virtual environment activated:

```powershell
.\venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- **API Base URL**: `http://127.0.0.1:8000`
- **Swagger UI Docs**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/health`

On startup, `init_db()` automatically creates all required database tables.

---

## Running the Frontend

In a separate PowerShell terminal:

```powershell
cd frontend
npm run dev
```

- **Frontend URL**: `http://localhost:5173` (or the port displayed by Vite in the terminal).

---

## How to Use the Application

1. **Start both servers** (Backend on port `8000` and Frontend on port `5173`).
2. **Verify Connection**: Check the backend status indicator in the application header.
3. **Upload Resumes**: Navigate to **Resumes** to upload `.pdf` or `.docx` candidate resumes and inspect extracted skills and parsed sections.
4. **Manage Jobs**: Navigate to **Jobs** to create new job postings with required skills or browse existing vacancies.
5. **Screen & Rank**: Navigate to **Matching** to evaluate a candidate resume against a specific job posting (viewing SBERT similarity, skill match score, matched skills, and missing skills) or rank all active jobs for a resume.
6. **Generate AI Insights**: Navigate to **GenAI** to generate resume improvement suggestions, recommended roles, or tailored interview practice questions.
7. **View Analytics**: Use the **Dashboard** view to monitor applicant and recruiter pipeline statistics.

---

## Sample Workflow

1. **Create a Job**: Post a "Backend Python Developer" role with required skills `["Python", "FastAPI", "SQL", "Docker"]`.
2. **Upload a Resume**: Upload a candidate's `resume.pdf` via the **Resumes** tab. The system extracts text, identifies skills (e.g., `Python`, `FastAPI`, `PostgreSQL`), and stores `resume_id = 1`.
3. **Run Screening**: Select `resume_id = 1` and the "Backend Python Developer" job in **Matching**. The backend computes:
   - SBERT cosine similarity score
   - Explicit skill match score, `matched_skills` (`["Python", "FastAPI"]`), and `missing_skills` (`["SQL", "Docker"]`)
   - 20-element tabular feature vector
4. **Review & GenAI**: Open **GenAI** for `resume_id = 1` to generate ATS improvement tips and tailored interview questions for the role.

---

## Screenshots

> *Placeholders — add screenshots of your running application here.*

- **Dashboard View**: `![Dashboard](docs/screenshots/dashboard.png)`
- **Resume Upload & Parsing**: `![Resumes](docs/screenshots/resumes.png)`
- **Candidate-Job Matching**: `![Matching](docs/screenshots/matching.png)`
- **GenAI Insights**: `![GenAI](docs/screenshots/genai.png)`

---

## Dataset and References

- **Raw Resume Dataset**: Located in `data/raw/resumes/master_resumes.jsonl` (see `data/raw/resumes/README.md` for dataset details).
- **Pre-trained Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace / Sentence-Transformers).
- **Frameworks & Libraries**: FastAPI, SQLAlchemy, LightGBM, scikit-learn, PyMuPDF, `python-docx`, React, Vite, Google `google-genai`.

---

## Future Enhancements

- Integrate live LightGBM fit-class inference (`No Fit` / `Potential Fit` / `Good Fit`) directly into the FastAPI `/api/v1/matching/screen-candidate` response.
- Add user authentication and role-based access control (Recruiter vs. Applicant) using `SECRET_KEY`.
- Add Docker and `docker-compose.yml` support for containerized deployment with PostgreSQL.
- Support batch resume uploads and automated email/notification workflows.

---

## Contributors

- **Project Author(s)**: *Add your name(s), GitHub profile(s), and academic details here.*
