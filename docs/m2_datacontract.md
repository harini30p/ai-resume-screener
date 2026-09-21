# M2 Data Contract

## Purpose

This document defines the information required by the M2
Matching, Machine Learning, Ranking, and Explainable AI modules.

M2 receives structured candidate and job information from M1.

---

## Candidate Input

Each candidate should provide:

- `candidate_id` — unique candidate identifier
- `resume_text` — cleaned resume text
- `skills` — extracted skills
- `experience_years` — total relevant experience
- `education` — education information

Example:

```json
{
  "candidate_id": "C001",
  "resume_text": "Python developer with experience in machine learning...",
  "skills": ["Python", "SQL", "Machine Learning"],
  "experience_years": 2,
  "education": "B.Tech Computer Science"
}