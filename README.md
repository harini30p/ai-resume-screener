# AI Resume Screener

AI-powered resume screening, recruitment, and candidate intelligence platform.

---

## Architecture Overview

- **M1 (Data & NLP Parsing)**: Dataset cleaning, structured resume and job description parsing, and explicit skill extraction (`ai/parsing/`).
- **M2 (Matching & Ranking Foundation)**: SBERT semantic embeddings, cosine similarity, explicit skill matching, and 20 deterministic tabular features (`ai/matching/`).
- **M3 (Full-Stack & Generative AI)**:
  - **Database Layer**: SQLAlchemy ORM with PostgreSQL support and SQLite fallback (`database/`).
  - **FastAPI Backend**: REST API under `/api/v1` for resumes, jobs, matching, feedback, dashboards, and GenAI features (`backend/`).
  - **Generative AI Features**: Gemini-powered candidate intelligence using the official `google-genai` SDK (`backend/services/gemini_service.py` & `backend/routers/genai.py`).

---

## Environment Configuration

Copy the example environment file:
```bash
cp .env.example .env
```

Configure the following variables in your `.env` file:
```env
# Database connection (falls back to local SQLite if omitted)
DATABASE_URL=postgresql://user:password@localhost:5432/resume_screener

# Google Gemini API Configuration
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash

# Security (for future authentication phases)
SECRET_KEY=your_secret_key_here
```

> **Note**: Never commit your `.env` file. It is automatically ignored by Git.

---

## API Endpoints

### 1. Health & Core
- `GET /health`: Operational health check.

### 2. Resumes (`/api/v1/resumes`)
- `POST /api/v1/resumes/upload`: Upload candidate resume in PDF or DOCX format.
- `GET /api/v1/resumes`: List uploaded candidate resumes with pagination.
- `GET /api/v1/resumes/{resume_id}`: Retrieve parsed candidate details.

### 3. Jobs (`/api/v1/jobs`)
- `POST /api/v1/jobs`: Create a new job vacancy posting.
- `GET /api/v1/jobs`: List available job postings with category filters.
- `GET /api/v1/jobs/{job_id}`: Retrieve detailed job description and required skills.

### 4. Matching & Screening (`/api/v1/matching`)
- `POST /api/v1/matching/screen-candidate`: Compute SBERT similarity, skill matching, and tabular feature vector.
- `POST /api/v1/matching/rank-jobs-for-resume`: Rank all active job openings for a given resume.

### 5. Recruiter Feedback (`/api/v1/feedback`)
- `POST /api/v1/feedback/submit`: Submit recruiter rating (1–5) and review notes.
- `GET /api/v1/feedback/job/{job_id}`: Retrieve feedback records for a job.

### 6. Analytics Dashboards (`/api/v1/dashboard`)
- `GET /api/v1/dashboard/applicant-stats`: Aggregate metrics for applicants.
- `GET /api/v1/dashboard/recruiter-stats`: Aggregate hiring pipeline metrics for recruiters.

### 7. Generative AI Features (`/api/v1/genai`)

Powered by the official `google-genai` SDK and configured model. All outputs are persisted to the `ai_insights` table.

#### A. Resume Improvement Suggestions
- **Endpoint**: `POST /api/v1/genai/resume-improvements`
- **Request Body**:
  ```json
  {
    "resume_id": 1
  }
  ```
- **Response**: Actionable ATS readability score, key strengths, bullet-point revisions, and skill gap advice strictly based on actual resume content.

#### B. Recommended Job Roles
- **Endpoint**: `POST /api/v1/genai/recommended-roles`
- **Request Body**:
  ```json
  {
    "resume_id": 1
  }
  ```
- **Response**: Tailored role recommendations with match rationale and strategic career trajectory pathways. Prioritizes active platform vacancies where relevant without claiming predictive hiring probabilities.

#### C. Tailored Interview Practice Questions
- **Endpoint**: `POST /api/v1/genai/interview-questions`
- **Request Body**:
  ```json
  {
    "resume_id": 1,
    "job_id": "job_123"
  }
  ```
- **Response**: Tailored technical, behavioral (STAR method), and situational scenario questions targeting the candidate's actual background and the specific job requirements. Includes practice disclaimer.

#### D. Retrieve Stored Insights
- **Endpoint**: `GET /api/v1/genai/insights/{resume_id}?job_id=optional_job_id`
- **Response**: Retrieves previously generated AI insights from the database without re-invoking the Gemini API.

---

## Running the Application Locally

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
Interactive API docs available at: `http://127.0.0.1:8000/docs`
