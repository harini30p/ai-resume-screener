\# M1 → M2 Data Handoff



\## Current Team Responsibilities



\### M1 — Data + NLP/Parsing



Completed:



\* Resume dataset collection and cleaning

\* Job description dataset collection and cleaning

\* Resume parsing

\* Job description parsing

\* Skill extraction

\* Education extraction

\* Experience extraction

\* Project extraction



\### Additional M2 Work Taken by M1



The following M2 responsibilities are additionally assigned to this member:



\* SBERT embedding generation

\* Resume–Job Description similarity

\* Resume–Job Description matching

\* Basic matching/ranking pipeline



\### Remaining M2 Work



The remaining M2 member will handle:



\* ML-based resume–job fit prediction

\* Feature engineering

\* Model training

\* Model evaluation

\* Advanced candidate/job ranking

\* Evaluation metrics



\### M3 Responsibilities



M3 will handle:



\* XAI / explainable AI

\* Generative explanations

\* Explanation generation based on matching results

\* Final explanation/interface integration



\---



\# M1 Processed Data



\## Resume Data



\### 1. Cleaned resumes



File:



`data/processed/resumes\_cleaned.jsonl`



Records:



`4777`



Personal name, email, and phone fields have been removed.



\### 2. Parsed resumes



File:



`data/processed/resumes\_parsed.jsonl`



Records:



`4777`



Main fields:



\* `location`

\* `summary`

\* `experience`

\* `education`

\* `skills`

\* `projects`

\* `certifications`



\### 3. Resumes with extracted skills



File:



`data/processed/resumes\_with\_skills.jsonl`



Records:



`4777`



Additional field:



\* `extracted\_skills`



The current skill extractor detects 46 skills from the configured vocabulary.



\### 4. Structurally processed resumes



File:



`data/processed/resumes\_structured.jsonl`



Records:



`4777`



This is the latest M1 resume output.



It contains:



\* cleaned resume information

\* extracted skills

\* structured education

\* structured experience

\* structured projects



Missing information is represented by empty lists rather than invented data.



\---



\# Job Data



\### 1. Cleaned job descriptions



File:



`data/processed/jobs\_cleaned.jsonl`



Records:



`1167`



Fields:



\* `job\_id`

\* `category`

\* `job\_title`

\* `job\_description`

\* `job\_skill\_set`



\### 2. Parsed job descriptions



File:



`data/processed/jobs\_parsed.jsonl`



Records:



`1167`



Fields:



\* `job\_id`

\* `category`

\* `job\_title`

\* `job\_description`

\* `required\_skills`



\---



\# Recommended Inputs for M2 Matching



For resume-side processing:



`data/processed/resumes\_structured.jsonl`



For job-side processing:



`data/processed/jobs\_parsed.jsonl`



These are the latest M1 outputs and should be used for the SBERT and matching pipeline.



\---



\# Raw Data



Raw datasets are stored under:



`data/raw/`



They are intentionally not committed to the main Git repository.



\---



\# Git Branch



M1 work is on:



`m1-data-nlp`



The completed M1 work has been pushed to GitHub.



The additional SBERT and matching work will also be developed on this branch unless the team later decides to create a separate branch.



\---



\# Pipeline



The current planned pipeline is:



M1:



`Raw Data → Cleaning → Parsing → Skill/Section Extraction`



↓



Your M2 work:



`Resume/JD Text → SBERT Embeddings → Cosine Similarity → Matching`



↓



Remaining M2:



`Matching Features → ML Fit Prediction → Evaluation → Advanced Ranking`



↓



M3:



`Matching Results → XAI / Generative Explanation`



\---



\# Notes



This document can be updated whenever team responsibilities, processed files, datasets, or project architecture change.



