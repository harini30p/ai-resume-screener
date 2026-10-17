import { useEffect, useState } from 'react';
import { getJobs, getResumes, rankJobsForResume, screenCandidate } from '../api';

export default function MatchingView({
  activeResume,
  setActiveResume,
  initialJobId,
  onNavigate,
}) {
  const [resumes, setResumes] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [loadingData, setLoadingData] = useState(true);

  // Selected inputs
  const [selectedResumeId, setSelectedResumeId] = useState('');
  const [selectedJobId, setSelectedJobId] = useState(initialJobId || '');

  // Sub-tabs: 'screen' (1-on-1) or 'rank' (rank all jobs)
  const [activeTab, setActiveTab] = useState('screen');

  // Screen Candidate State
  const [screening, setScreening] = useState(false);
  const [screenResult, setScreenResult] = useState(null);
  const [screenError, setScreenError] = useState(null);

  // Rank Jobs State
  const [ranking, setRanking] = useState(false);
  const [rankedJobs, setRankedJobs] = useState([]);
  const [rankError, setRankError] = useState(null);

  // Derived effective resume ID: selected if manually set, otherwise activeResume.id, otherwise first resume
  const effectiveResumeId =
    selectedResumeId ||
    (activeResume?.id ? String(activeResume.id) : '') ||
    (resumes.length > 0 ? String(resumes[0].id) : '');

  // Derived effective job ID
  const effectiveJobId =
    selectedJobId ||
    (initialJobId || '') ||
    (jobs.length > 0 ? jobs[0].id : '');

  // Load resumes and active jobs for selectors
  useEffect(() => {
    let isMounted = true;
    const fetchResources = async () => {
      try {
        const [resumesData, jobsData] = await Promise.all([
          getResumes(0, 100),
          getJobs(true),
        ]);
        if (!isMounted) return;
        setResumes(resumesData || []);
        setJobs(jobsData || []);
        setLoadingData(false);
      } catch {
        if (isMounted) setLoadingData(false);
      }
    };

    fetchResources();
    return () => {
      isMounted = false;
    };
  }, []);

  const handleResumeSelectChange = (e) => {
    const rId = e.target.value;
    setSelectedResumeId(rId);
    const found = resumes.find((r) => String(r.id) === rId);
    if (found) {
      setActiveResume(found);
    }
  };

  // Run 1-on-1 screening
  const handleScreenCandidate = async (e) => {
    e.preventDefault();
    if (!effectiveResumeId || !effectiveJobId) {
      setScreenError('Please select both a candidate resume and a job description.');
      return;
    }

    setScreening(true);
    setScreenError(null);
    setScreenResult(null);

    try {
      const result = await screenCandidate({
        resume_id: Number(effectiveResumeId),
        job_id: effectiveJobId,
        persist: true,
      });
      setScreenResult(result);
    } catch (err) {
      setScreenError(err.message);
    } finally {
      setScreening(false);
    }
  };

  // Run Rank Jobs for Resume
  const handleRankJobs = async (e) => {
    e.preventDefault();
    if (!effectiveResumeId) {
      setRankError('Please select a candidate resume to rank vacancies.');
      return;
    }

    setRanking(true);
    setRankError(null);
    setRankedJobs([]);

    try {
      const results = await rankJobsForResume({
        resume_id: Number(effectiveResumeId),
        top_k: 10,
      });
      setRankedJobs(results || []);
    } catch (err) {
      setRankError(err.message);
    } finally {
      setRanking(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Disclaimer Callout Box */}
      <div className="disclaimer-box">
        <strong>Important Methodology Notice:</strong> SBERT semantic similarity scores represent
        contextual embedding vector closeness between candidate resume text and job posting requirements.
        <strong> Similarity scores are algorithmic fit indicators and are NOT probabilities of getting hired.</strong>
      </div>

      {/* Tabs Header */}
      <div className="tabs-header">
        <button
          type="button"
          className={`tab-btn ${activeTab === 'screen' ? 'active' : ''}`}
          onClick={() => setActiveTab('screen')}
        >
          Candidate Screening (1-on-1 Evaluation)
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === 'rank' ? 'active' : ''}`}
          onClick={() => setActiveTab('rank')}
        >
          Rank Available Jobs for Resume
        </button>
      </div>

      {loadingData ? (
        <div className="card loading-box">
          <div className="spinner"></div>
          <p>Loading candidate resumes and job postings...</p>
        </div>
      ) : resumes.length === 0 || jobs.length === 0 ? (
        <div className="card empty-state">
          <div className="empty-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <circle cx="12" cy="12" r="10"></circle>
              <line x1="12" y1="8" x2="12" y2="12"></line>
              <line x1="12" y1="16" x2="12.01" y2="16"></line>
            </svg>
          </div>
          <h3>Missing Candidates or Job Postings</h3>
          <p>
            Matching requires at least one uploaded resume and one active job posting in the database.
          </p>
          <div style={{ display: 'flex', gap: '0.75rem', marginTop: '0.5rem' }}>
            {resumes.length === 0 && (
              <button type="button" className="btn btn-primary" onClick={() => onNavigate('resumes')}>
                Upload Resume First
              </button>
            )}
            {jobs.length === 0 && (
              <button type="button" className="btn btn-secondary" onClick={() => onNavigate('jobs')}>
                Create Job Posting First
              </button>
            )}
          </div>
        </div>
      ) : activeTab === 'screen' ? (
        /* ================= 1-on-1 SCREENING TAB ================= */
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          {/* Selector Card */}
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <h2>Screen Candidate Against Target Job</h2>
                <div className="card-subtitle">
                  Computes SBERT semantic similarity, explicit skill intersection, and stores the evaluation
                </div>
              </div>
            </div>

            <form onSubmit={handleScreenCandidate}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1.25rem' }}>
                <div className="form-group">
                  <label htmlFor="matching-resume-select">Select Candidate Resume *</label>
                  <select
                    id="matching-resume-select"
                    value={effectiveResumeId}
                    onChange={handleResumeSelectChange}
                    required
                  >
                    <option value="">-- Choose Resume --</option>
                    {resumes.map((r) => (
                      <option key={r.id} value={r.id}>
                        #{r.id} - {r.filename}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="form-group">
                  <label htmlFor="matching-job-select">Select Target Job Posting *</label>
                  <select
                    id="matching-job-select"
                    value={effectiveJobId}
                    onChange={(e) => setSelectedJobId(e.target.value)}
                    required
                  >
                    <option value="">-- Choose Job --</option>
                    {jobs.map((j) => (
                      <option key={j.id} value={j.id}>
                        {j.job_title} ({j.category || 'General'}) [{j.id}]
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '0.5rem' }}>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={screening || !effectiveResumeId || !effectiveJobId}
                >
                  {screening ? (
                    <>
                      <div className="spinner" style={{ width: '16px', height: '16px', borderWidth: '2px' }}></div>
                      <span>Evaluating Candidate...</span>
                    </>
                  ) : (
                    <>
                      <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2.5">
                        <polyline points="20 6 9 17 4 12"></polyline>
                      </svg>
                      <span>Run Screening Evaluation</span>
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>

          {screenError && (
            <div className="alert alert-error">
              <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="8" x2="12" y2="12"></line>
              </svg>
              <div>{screenError}</div>
            </div>
          )}

          {/* Screening Evaluation Result Card */}
          {screenResult && (
            <div className="card" style={{ borderLeft: '4px solid var(--primary)' }}>
              <div className="card-header">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.2rem' }}>
                    <span className="badge badge-primary">Evaluation Result</span>
                    <span className="badge badge-neutral">Persisted in Database</span>
                  </div>
                  <h3 style={{ fontSize: '1.2rem', fontWeight: 800 }}>
                    {screenResult.job_title} (Job ID: {screenResult.job_id})
                  </h3>
                  <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                    Evaluated Resume ID: #{screenResult.resume_id}
                  </div>
                </div>

                <button
                  type="button"
                  className="btn btn-accent btn-sm"
                  onClick={() => {
                    const r = resumes.find((res) => res.id === screenResult.resume_id);
                    if (r) setActiveResume(r);
                    if (onNavigate) onNavigate('genai', { targetJobId: screenResult.job_id });
                  }}
                >
                  Generate Interview Questions &rarr;
                </button>
              </div>

              {/* Dual Score Cards */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1.25rem', margin: '1.25rem 0' }}>
                {/* SBERT Similarity Score */}
                <div style={{ padding: '1.25rem', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-lg)', border: '1px solid var(--card-border)' }}>
                  <div style={{ fontSize: '0.8rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-secondary)' }}>
                    SBERT Semantic Similarity
                  </div>
                  <div style={{ fontSize: '2.2rem', fontWeight: 800, color: 'var(--primary)', marginTop: '0.35rem', letterSpacing: '-0.03em' }}>
                    {typeof screenResult.similarity_score === 'number'
                      ? screenResult.similarity_score.toFixed(4)
                      : 'N/A'}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                    Cosine embedding similarity (scale -1.0 to 1.0). Algorithmic relevance measure, not a probability.
                  </div>
                </div>

                {/* Skill Match Overlap Score */}
                <div style={{ padding: '1.25rem', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-lg)', border: '1px solid var(--card-border)' }}>
                  <div style={{ fontSize: '0.8rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-secondary)' }}>
                    Required Skill Match
                  </div>
                  <div style={{ fontSize: '2.2rem', fontWeight: 800, color: '#059669', marginTop: '0.35rem', letterSpacing: '-0.03em' }}>
                    {typeof screenResult.skill_match_score === 'number'
                      ? `${Math.round(screenResult.skill_match_score * 100)}%`
                      : '0%'}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                    Percentage of job-required skills present in candidate resume
                  </div>
                  <div style={{ height: '6px', backgroundColor: '#e2e8f0', borderRadius: '3px', marginTop: '0.75rem', overflow: 'hidden' }}>
                    <div
                      style={{
                        height: '100%',
                        backgroundColor: '#10b981',
                        width: `${Math.min(100, Math.max(0, Math.round((screenResult.skill_match_score || 0) * 100)))}%`,
                        transition: 'width 0.5s ease',
                      }}
                    ></div>
                  </div>
                </div>
              </div>

              {/* Matched & Missing Skills Breakdown */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '1.25rem' }}>
                {/* Matched Skills */}
                <div style={{ padding: '1.15rem', backgroundColor: '#ecfdf5', borderRadius: 'var(--radius-md)', border: '1px solid #a7f3d0' }}>
                  <div style={{ fontWeight: 700, fontSize: '0.88rem', color: '#065f46', marginBottom: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="3">
                      <polyline points="20 6 9 17 4 12"></polyline>
                    </svg>
                    <span>Matched Skills ({screenResult.matched_skills?.length || 0})</span>
                  </div>
                  {screenResult.matched_skills?.length > 0 ? (
                    <div className="skills-wrap">
                      {screenResult.matched_skills.map((skill, idx) => (
                        <span key={idx} className="skill-tag skill-matched">
                          ✓ {skill}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <div style={{ fontSize: '0.8rem', color: '#047857' }}>
                      No direct matching skills detected between candidate and vacancy.
                    </div>
                  )}
                </div>

                {/* Missing Skills */}
                <div style={{ padding: '1.15rem', backgroundColor: '#fff1f2', borderRadius: 'var(--radius-md)', border: '1px solid #fecdd3' }}>
                  <div style={{ fontWeight: 700, fontSize: '0.88rem', color: '#9f1239', marginBottom: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2.5">
                      <circle cx="12" cy="12" r="10"></circle>
                      <line x1="15" y1="9" x2="9" y2="15"></line>
                      <line x1="9" y1="9" x2="15" y2="15"></line>
                    </svg>
                    <span>Missing Required Skills ({screenResult.missing_skills?.length || 0})</span>
                  </div>
                  {screenResult.missing_skills?.length > 0 ? (
                    <div className="skills-wrap">
                      {screenResult.missing_skills.map((skill, idx) => (
                        <span key={idx} className="skill-tag skill-missing">
                          ✕ {skill}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <div style={{ fontSize: '0.8rem', color: '#9f1239' }}>
                      All required skills are covered by the candidate resume!
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      ) : (
        /* ================= RANK ALL JOBS TAB ================= */
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <h2>Rank Top Job Vacancies for Candidate Resume</h2>
                <div className="card-subtitle">
                  Compares candidate experience embeddings against all active postings using SBERT vector similarity
                </div>
              </div>
            </div>

            <form onSubmit={handleRankJobs}>
              <div style={{ display: 'flex', gap: '1rem', alignItems: 'flex-end', flexWrap: 'wrap' }}>
                <div className="form-group" style={{ flex: 1, minWidth: '260px', marginBottom: 0 }}>
                  <label htmlFor="rank-resume-select">Select Candidate Resume *</label>
                  <select
                    id="rank-resume-select"
                    value={effectiveResumeId}
                    onChange={handleResumeSelectChange}
                    required
                  >
                    <option value="">-- Choose Resume --</option>
                    {resumes.map((r) => (
                      <option key={r.id} value={r.id}>
                        #{r.id} - {r.filename}
                      </option>
                    ))}
                  </select>
                </div>

                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={ranking || !effectiveResumeId}
                >
                  {ranking ? (
                    <>
                      <div className="spinner" style={{ width: '16px', height: '16px', borderWidth: '2px' }}></div>
                      <span>Ranking Vacancies...</span>
                    </>
                  ) : (
                    <>
                      <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2">
                        <line x1="8" y1="6" x2="21" y2="6"></line>
                        <line x1="8" y1="12" x2="21" y2="12"></line>
                        <line x1="8" y1="18" x2="21" y2="18"></line>
                        <line x1="3" y1="6" x2="3.01" y2="6"></line>
                        <line x1="3" y1="12" x2="3.01" y2="12"></line>
                        <line x1="3" y1="18" x2="3.01" y2="18"></line>
                      </svg>
                      <span>Rank Matching Vacancies</span>
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>

          {rankError && (
            <div className="alert alert-error">
              <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="8" x2="12" y2="12"></line>
              </svg>
              <div>{rankError}</div>
            </div>
          )}

          {/* Ranked Jobs Results Table */}
          {rankedJobs.length > 0 && (
            <div className="card">
              <div className="card-header">
                <div className="card-title-group">
                  <h3>Top Matching Job Postings ({rankedJobs.length})</h3>
                  <div className="card-subtitle">
                    Sorted by semantic vector similarity score (descending)
                  </div>
                </div>
              </div>

              <div className="table-responsive">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th style={{ width: '70px' }}>Rank</th>
                      <th>Job Title & ID</th>
                      <th style={{ width: '180px' }}>Similarity Score</th>
                      <th style={{ width: '140px', textAlign: 'right' }}>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rankedJobs.map((item, idx) => (
                      <tr key={item.job_id || idx}>
                        <td>
                          <span
                            className="badge"
                            style={{
                              backgroundColor: idx === 0 ? '#eff6ff' : '#f1f5f9',
                              color: idx === 0 ? '#1d4ed8' : '#475569',
                              fontWeight: 800,
                              fontSize: '0.85rem',
                            }}
                          >
                            #{item.rank || idx + 1}
                          </span>
                        </td>
                        <td>
                          <div style={{ fontWeight: 700, fontSize: '0.95rem' }}>{item.job_title}</div>
                          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                            Job ID: {item.job_id}
                          </div>
                        </td>
                        <td>
                          <div style={{ fontWeight: 800, fontSize: '1.05rem', color: 'var(--primary)' }}>
                            {typeof item.similarity_score === 'number'
                              ? item.similarity_score.toFixed(4)
                              : '0.0000'}
                          </div>
                          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                            Cosine fit score
                          </div>
                        </td>
                        <td style={{ textAlign: 'right' }}>
                          <button
                            type="button"
                            className="btn btn-outline-primary btn-sm"
                            onClick={() => {
                              setSelectedJobId(item.job_id);
                              setActiveTab('screen');
                            }}
                          >
                            Inspect &rarr;
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
