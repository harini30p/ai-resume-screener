import { useEffect, useState } from 'react';
import {
  getInterviewQuestions,
  getJobs,
  getRecommendedRoles,
  getResumeImprovements,
  getResumes,
  getStoredInsights,
} from '../api';

export default function GenAIView({
  activeResume,
  setActiveResume,
  targetJobId,
  onNavigate,
}) {
  const [resumes, setResumes] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [loadingInitial, setLoadingInitial] = useState(true);

  // Selected state
  const [selectedResumeId, setSelectedResumeId] = useState('');
  const [selectedJobId, setSelectedJobId] = useState(targetJobId || '');

  // Sub-tabs: 'improvements', 'roles', 'interview', 'history'
  const [featureTab, setFeatureTab] = useState('improvements');

  // Async states
  const [loadingAction, setLoadingAction] = useState(false);
  const [apiError, setApiError] = useState(null);

  // Stored outputs
  const [improvementsData, setImprovementsData] = useState(null);
  const [rolesData, setRolesData] = useState(null);
  const [questionsData, setQuestionsData] = useState(null);

  // Historical stored insights from GET /genai/insights/{resume_id}
  const [storedInsightsList, setStoredInsightsList] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  // Derived effective IDs
  const effectiveResumeId =
    selectedResumeId ||
    (activeResume?.id ? String(activeResume.id) : '') ||
    (resumes.length > 0 ? String(resumes[0].id) : '');

  const effectiveJobId =
    selectedJobId ||
    (targetJobId || '') ||
    (jobs.length > 0 ? jobs[0].id : '');

  // Initial load
  useEffect(() => {
    let isMounted = true;
    const loadSelectors = async () => {
      try {
        const [rList, jList] = await Promise.all([getResumes(0, 100), getJobs(true)]);
        if (!isMounted) return;
        setResumes(rList || []);
        setJobs(jList || []);
        setLoadingInitial(false);
      } catch {
        if (isMounted) setLoadingInitial(false);
      }
    };

    loadSelectors();
    return () => {
      isMounted = false;
    };
  }, []);

  const handleResumeChange = (e) => {
    const idStr = e.target.value;
    setSelectedResumeId(idStr);
    const found = resumes.find((r) => String(r.id) === idStr);
    if (found) {
      setActiveResume(found);
    }
  };

  // Fetch history whenever switching to 'history' tab
  const loadHistory = async (rId) => {
    if (!rId) return;
    setLoadingHistory(true);
    try {
      const data = await getStoredInsights(Number(rId));
      setStoredInsightsList(data || []);
    } catch {
      setStoredInsightsList([]);
    } finally {
      setLoadingHistory(false);
    }
  };

  useEffect(() => {
    if (featureTab !== 'history' || !effectiveResumeId) return;
    let isMounted = true;
    async function fetchInsights() {
      try {
        const data = await getStoredInsights(Number(effectiveResumeId));
        if (isMounted) {
          setStoredInsightsList(data || []);
          setLoadingHistory(false);
        }
      } catch {
        if (isMounted) {
          setStoredInsightsList([]);
          setLoadingHistory(false);
        }
      }
    }
    fetchInsights();
    return () => {
      isMounted = false;
    };
  }, [featureTab, effectiveResumeId]);

  // Action: Generate Resume Improvements
  const handleGenerateImprovements = async () => {
    if (!effectiveResumeId) return;
    setLoadingAction(true);
    setApiError(null);
    try {
      const resp = await getResumeImprovements({ resume_id: Number(effectiveResumeId) });
      setImprovementsData(resp.improvement_suggestions);
    } catch (err) {
      setApiError(err);
    } finally {
      setLoadingAction(false);
    }
  };

  // Action: Generate Recommended Roles
  const handleGenerateRoles = async () => {
    if (!effectiveResumeId) return;
    setLoadingAction(true);
    setApiError(null);
    try {
      const resp = await getRecommendedRoles({ resume_id: Number(effectiveResumeId) });
      setRolesData(resp.recommended_roles);
    } catch (err) {
      setApiError(err);
    } finally {
      setLoadingAction(false);
    }
  };

  // Action: Generate Interview Questions
  const handleGenerateQuestions = async () => {
    if (!effectiveResumeId || !effectiveJobId) {
      setApiError(new Error('Please select both a candidate resume and target job vacancy.'));
      return;
    }
    setLoadingAction(true);
    setApiError(null);
    try {
      const resp = await getInterviewQuestions({
        resume_id: Number(effectiveResumeId),
        job_id: effectiveJobId,
      });
      setQuestionsData(resp.interview_questions);
    } catch (err) {
      setApiError(err);
    } finally {
      setLoadingAction(false);
    }
  };

  const isGeminiUnavailable =
    apiError &&
    (apiError.status === 503 ||
      apiError.message?.toLowerCase().includes('gemini_api_key') ||
      apiError.message?.toLowerCase().includes('unavailable') ||
      apiError.status === 502);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Active Resume Requirement Notice / Selector Card */}
      <div className="card">
        <div className="card-header">
          <div className="card-title-group">
            <h2>Select Candidate for Generative AI Analysis</h2>
            <div className="card-subtitle">
              Generates tailored improvements, career trajectories, and interview practice questions
            </div>
          </div>
        </div>

        {loadingInitial ? (
          <div className="loading-box">
            <div className="spinner"></div>
            <p>Loading candidate documents...</p>
          </div>
        ) : resumes.length === 0 ? (
          <div className="empty-state" style={{ padding: '1.5rem' }}>
            <p>No uploaded resumes found. Please upload a resume before requesting AI insights.</p>
            <button type="button" className="btn btn-primary btn-sm" onClick={() => onNavigate('resumes')}>
              Upload Resume &rarr;
            </button>
          </div>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem', alignItems: 'flex-end' }}>
            <div className="form-group" style={{ marginBottom: 0 }}>
              <label htmlFor="genai-resume-select">Active Candidate Resume *</label>
              <select
                id="genai-resume-select"
                value={effectiveResumeId}
                onChange={handleResumeChange}
              >
                {resumes.map((r) => (
                  <option key={r.id} value={r.id}>
                    #{r.id} - {r.filename}
                  </option>
                ))}
              </select>
            </div>

            {featureTab === 'interview' && (
              <div className="form-group" style={{ marginBottom: 0 }}>
                <label htmlFor="genai-job-select">Target Job Description *</label>
                <select
                  id="genai-job-select"
                  value={effectiveJobId}
                  onChange={(e) => setSelectedJobId(e.target.value)}
                >
                  <option value="">-- Choose Job --</option>
                  {jobs.map((j) => (
                    <option key={j.id} value={j.id}>
                      {j.job_title} [{j.id}]
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Feature Tabs */}
      <div className="tabs-header">
        <button
          type="button"
          className={`tab-btn ${featureTab === 'improvements' ? 'active' : ''}`}
          onClick={() => {
            setFeatureTab('improvements');
            setApiError(null);
          }}
        >
          Resume Improvements & ATS Score
        </button>
        <button
          type="button"
          className={`tab-btn ${featureTab === 'roles' ? 'active' : ''}`}
          onClick={() => {
            setFeatureTab('roles');
            setApiError(null);
          }}
        >
          Recommended Career Roles
        </button>
        <button
          type="button"
          className={`tab-btn ${featureTab === 'interview' ? 'active' : ''}`}
          onClick={() => {
            setFeatureTab('interview');
            setApiError(null);
          }}
        >
          Tailored Interview Questions
        </button>
        <button
          type="button"
          className={`tab-btn ${featureTab === 'history' ? 'active' : ''}`}
          onClick={() => {
            setFeatureTab('history');
            setApiError(null);
          }}
        >
          Stored Insights History
        </button>
      </div>

      {/* Gemini Fallback / Error Banner */}
      {apiError && (
        <div className={`alert ${isGeminiUnavailable ? 'alert-warning' : 'alert-error'}`}>
          <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2" style={{ flexShrink: 0 }}>
            <circle cx="12" cy="12" r="10"></circle>
            <line x1="12" y1="8" x2="12" y2="12"></line>
            <line x1="12" y1="16" x2="12.01" y2="16"></line>
          </svg>
          <div>
            <strong>
              {isGeminiUnavailable
                ? 'Gemini Generative AI is currently unavailable or unconfigured:'
                : 'Generative AI Request Failed:'}
            </strong>{' '}
            {apiError.message}
            {isGeminiUnavailable && (
              <div style={{ marginTop: '0.4rem', fontSize: '0.82rem', color: '#92400e' }}>
                Tip: Configure a valid <code>GEMINI_API_KEY</code> in the project's root <code>.env</code> file
                to enable live Gemini API calls, or check that your Gemini quota has not exceeded limits.
              </div>
            )}
          </div>
        </div>
      )}

      {/* ================= TAB 1: RESUME IMPROVEMENTS ================= */}
      {featureTab === 'improvements' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div className="card">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
              <div>
                <h3 style={{ fontSize: '1.15rem', fontWeight: 800 }}>ATS Compatibility & Improvement Advice</h3>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  Actionable suggestions, bullet-point revisions, and skill gap guidance
                </div>
              </div>

              <button
                type="button"
                className="btn btn-primary"
                onClick={handleGenerateImprovements}
                disabled={loadingAction || !effectiveResumeId}
              >
                {loadingAction ? (
                  <>
                    <div className="spinner" style={{ width: '16px', height: '16px', borderWidth: '2px' }}></div>
                    <span>Analyzing Resume with Gemini...</span>
                  </>
                ) : (
                  <>
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"></path>
                    </svg>
                    <span>Generate Improvement Suggestions</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {improvementsData && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              {/* ATS Score & Overall Assessment */}
              <div className="card" style={{ borderLeft: '4px solid #8b5cf6' }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1.5rem', alignItems: 'center' }}>
                  <div>
                    <span className="badge badge-purple" style={{ marginBottom: '0.5rem' }}>
                      AI-Generated Qualitative Assessment
                    </span>
                    <div style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
                      ATS Compatibility Score
                    </div>
                    <div style={{ fontSize: '2.75rem', fontWeight: 800, color: '#7c3aed', letterSpacing: '-0.03em', lineHeight: 1.1 }}>
                      {improvementsData.ats_compatibility_score ?? 70}/100
                    </div>
                    <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '0.35rem' }}>
                      * Note: This score is an AI-generated qualitative assessment -- NOT a validated ATS measurement or hiring guarantee.
                    </div>
                  </div>

                  <div style={{ padding: '1rem', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-md)', border: '1px solid var(--card-border)' }}>
                    <div style={{ fontWeight: 700, fontSize: '0.9rem', marginBottom: '0.35rem' }}>
                      Overall Assessment
                    </div>
                    <div style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                      {improvementsData.overall_assessment}
                    </div>
                  </div>
                </div>
              </div>

              {/* Key Strengths */}
              {Array.isArray(improvementsData.key_strengths) && improvementsData.key_strengths.length > 0 && (
                <div className="card">
                  <h3 style={{ fontSize: '1rem', fontWeight: 800, marginBottom: '0.75rem', color: '#065f46' }}>
                    Key Profile Strengths
                  </h3>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '0.75rem' }}>
                    {improvementsData.key_strengths.map((str, idx) => (
                      <div key={idx} style={{ padding: '0.75rem', backgroundColor: '#ecfdf5', border: '1px solid #a7f3d0', borderRadius: 'var(--radius-md)', fontSize: '0.85rem', color: '#065f46' }}>
                        ✓ {str}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Critical Improvements */}
              {Array.isArray(improvementsData.critical_improvements) && improvementsData.critical_improvements.length > 0 && (
                <div className="card">
                  <h3 style={{ fontSize: '1rem', fontWeight: 800, marginBottom: '1rem' }}>
                    Actionable Improvement Recommendations
                  </h3>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                    {improvementsData.critical_improvements.map((item, idx) => (
                      <div
                        key={idx}
                        style={{
                          padding: '1rem 1.25rem',
                          border: '1px solid var(--card-border)',
                          borderRadius: 'var(--radius-md)',
                          backgroundColor: '#ffffff',
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.4rem' }}>
                          <span className="badge badge-warning">{item.category || 'Content & Impact'}</span>
                        </div>
                        <div style={{ fontWeight: 700, fontSize: '0.92rem', color: 'var(--text-primary)' }}>
                          {item.suggestion}
                        </div>
                        {item.example_revision && (
                          <div style={{ marginTop: '0.65rem', padding: '0.75rem', backgroundColor: '#f1f5f9', borderRadius: 'var(--radius-sm)', fontSize: '0.82rem', fontFamily: 'var(--font-mono)' }}>
                            <strong>Example Revision:</strong> {item.example_revision}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Skill Gap & Formatting Guidance */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem' }}>
                {Array.isArray(improvementsData.skill_gap_advice) && improvementsData.skill_gap_advice.length > 0 && (
                  <div className="card">
                    <h3 style={{ fontSize: '0.95rem', fontWeight: 800, marginBottom: '0.75rem' }}>
                      Skill Gap & Upskilling Advice
                    </h3>
                    <ul style={{ margin: '0 0 0 1.25rem', padding: 0, fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                      {improvementsData.skill_gap_advice.map((adv, idx) => (
                        <li key={idx} style={{ marginBottom: '0.35rem' }}>
                          {adv}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {Array.isArray(improvementsData.formatting_and_structure) && improvementsData.formatting_and_structure.length > 0 && (
                  <div className="card">
                    <h3 style={{ fontSize: '0.95rem', fontWeight: 800, marginBottom: '0.75rem' }}>
                      Formatting & ATS Layout Guidance
                    </h3>
                    <ul style={{ margin: '0 0 0 1.25rem', padding: 0, fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                      {improvementsData.formatting_and_structure.map((fmt, idx) => (
                        <li key={idx} style={{ marginBottom: '0.35rem' }}>
                          {fmt}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* ================= TAB 2: RECOMMENDED ROLES ================= */}
      {featureTab === 'roles' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div className="card">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
              <div>
                <h3 style={{ fontSize: '1.15rem', fontWeight: 800 }}>Recommended Job Roles & Career Trajectory</h3>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  Evaluates candidate experience against technology market demand and active job openings
                </div>
              </div>

              <button
                type="button"
                className="btn btn-primary"
                onClick={handleGenerateRoles}
                disabled={loadingAction || !effectiveResumeId}
              >
                {loadingAction ? (
                  <>
                    <div className="spinner" style={{ width: '16px', height: '16px', borderWidth: '2px' }}></div>
                    <span>Evaluating Trajectory...</span>
                  </>
                ) : (
                  <>
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2">
                      <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon>
                    </svg>
                    <span>Generate Recommended Roles</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {rolesData && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              {rolesData.career_trajectory_summary && (
                <div className="card" style={{ backgroundColor: '#f0f9ff', borderColor: '#bae6fd' }}>
                  <h3 style={{ fontSize: '0.95rem', fontWeight: 800, color: '#0369a1', marginBottom: '0.35rem' }}>
                    Career Trajectory Summary
                  </h3>
                  <div style={{ fontSize: '0.9rem', color: '#0c4a6e', lineHeight: 1.5 }}>
                    {rolesData.career_trajectory_summary}
                  </div>
                </div>
              )}

              {Array.isArray(rolesData.recommended_roles) && rolesData.recommended_roles.length > 0 && (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem' }}>
                  {rolesData.recommended_roles.map((role, idx) => (
                    <div key={idx} className="card" style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                        <span className="badge badge-primary">Recommended Position</span>
                      </div>
                      <h3 style={{ fontSize: '1.15rem', fontWeight: 800 }}>{role.role_title}</h3>
                      <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                        {role.match_rationale}
                      </div>

                      {Array.isArray(role.key_matching_skills) && role.key_matching_skills.length > 0 && (
                        <div>
                          <div style={{ fontSize: '0.75rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>
                            Key Matching Skills
                          </div>
                          <div className="skills-wrap">
                            {role.key_matching_skills.map((s, sIdx) => (
                              <span key={sIdx} className="skill-tag skill-matched">
                                {s}
                              </span>
                            ))}
                          </div>
                        </div>
                      )}

                      {Array.isArray(role.growth_areas) && role.growth_areas.length > 0 && (
                        <div style={{ marginTop: 'auto', paddingTop: '0.5rem' }}>
                          <div style={{ fontSize: '0.75rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>
                            Growth Areas
                          </div>
                          <div className="skills-wrap">
                            {role.growth_areas.map((g, gIdx) => (
                              <span key={gIdx} className="skill-tag" style={{ backgroundColor: '#fffbeb', color: '#92400e', borderColor: '#fde68a' }}>
                                {g}
                              </span>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* ================= TAB 3: INTERVIEW QUESTIONS ================= */}
      {featureTab === 'interview' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div className="card">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
              <div>
                <h3 style={{ fontSize: '1.15rem', fontWeight: 800 }}>Tailored Interview Preparation Questions</h3>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  Technical deep-dives, STAR-format behavioral prompts & realistic architecture scenarios
                </div>
              </div>

              <button
                type="button"
                className="btn btn-primary"
                onClick={handleGenerateQuestions}
                disabled={loadingAction || !effectiveResumeId || !effectiveJobId}
              >
                {loadingAction ? (
                  <>
                    <div className="spinner" style={{ width: '16px', height: '16px', borderWidth: '2px' }}></div>
                    <span>Formulating Questions...</span>
                  </>
                ) : (
                  <>
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
                    </svg>
                    <span>Generate Tailored Questions</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {questionsData && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              {questionsData.disclaimer && (
                <div className="disclaimer-box">
                  <strong>Interview Disclaimer:</strong> {questionsData.disclaimer}
                </div>
              )}

              {Array.isArray(questionsData.technical_questions) && questionsData.technical_questions.length > 0 && (
                <div className="card">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
                    <span className="badge badge-primary">Technical Knowledge</span>
                    <h3 style={{ fontSize: '1.05rem', fontWeight: 800 }}>Technical Architecture & Stack Questions</h3>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                    {questionsData.technical_questions.map((q, idx) => (
                      <div key={idx} style={{ padding: '1rem', border: '1px solid var(--card-border)', borderRadius: 'var(--radius-md)' }}>
                        <div style={{ fontWeight: 700, fontSize: '0.95rem', color: 'var(--text-primary)' }}>
                          Q{idx + 1}: {q.question}
                        </div>
                        {q.context_or_skill && (
                          <div style={{ fontSize: '0.8rem', color: 'var(--primary)', marginTop: '0.35rem' }}>
                            Focus Area: <strong>{q.context_or_skill}</strong>
                          </div>
                        )}
                        {q.evaluation_criteria && (
                          <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '0.45rem', backgroundColor: '#f8fafc', padding: '0.5rem 0.75rem', borderRadius: 'var(--radius-sm)' }}>
                            <strong>Evaluation Criteria:</strong> {q.evaluation_criteria}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {Array.isArray(questionsData.behavioral_questions) && questionsData.behavioral_questions.length > 0 && (
                <div className="card">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
                    <span className="badge badge-success">Behavioral (STAR)</span>
                    <h3 style={{ fontSize: '1.05rem', fontWeight: 800 }}>Behavioral & Competency Questions</h3>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                    {questionsData.behavioral_questions.map((q, idx) => (
                      <div key={idx} style={{ padding: '1rem', border: '1px solid var(--card-border)', borderRadius: 'var(--radius-md)' }}>
                        <div style={{ fontWeight: 700, fontSize: '0.95rem', color: 'var(--text-primary)' }}>
                          Q{idx + 1}: {q.question}
                        </div>
                        {q.context_or_competency && (
                          <div style={{ fontSize: '0.8rem', color: '#059669', marginTop: '0.35rem' }}>
                            Competency: <strong>{q.context_or_competency}</strong>
                          </div>
                        )}
                        {q.evaluation_criteria && (
                          <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '0.45rem', backgroundColor: '#f8fafc', padding: '0.5rem 0.75rem', borderRadius: 'var(--radius-sm)' }}>
                            <strong>Evaluation Criteria:</strong> {q.evaluation_criteria}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {Array.isArray(questionsData.situational_questions) && questionsData.situational_questions.length > 0 && (
                <div className="card">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
                    <span className="badge badge-purple">Scenario Handling</span>
                    <h3 style={{ fontSize: '1.05rem', fontWeight: 800 }}>Situational Dilemma & Production Scenarios</h3>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                    {questionsData.situational_questions.map((q, idx) => (
                      <div key={idx} style={{ padding: '1rem', border: '1px solid var(--card-border)', borderRadius: 'var(--radius-md)' }}>
                        <div style={{ fontWeight: 700, fontSize: '0.95rem', color: 'var(--text-primary)' }}>
                          Q{idx + 1}: {q.question}
                        </div>
                        {q.scenario && (
                          <div style={{ fontSize: '0.82rem', color: '#6d28d9', marginTop: '0.35rem', backgroundColor: '#f5f3ff', padding: '0.5rem 0.75rem', borderRadius: 'var(--radius-sm)' }}>
                            <strong>Scenario:</strong> {q.scenario}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* ================= TAB 4: STORED INSIGHTS HISTORY ================= */}
      {featureTab === 'history' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div className="card">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.75rem' }}>
              <div>
                <h3 style={{ fontSize: '1.15rem', fontWeight: 800 }}>Previously Stored AI Insights</h3>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  Reload previously persisted GenAI analyses for resume #{effectiveResumeId} without re-querying Gemini
                </div>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => loadHistory(effectiveResumeId)}
                disabled={loadingHistory || !effectiveResumeId}
              >
                {loadingHistory ? 'Loading...' : 'Refresh History'}
              </button>
            </div>
          </div>

          {loadingHistory ? (
            <div className="card loading-box">
              <div className="spinner"></div>
              <p>Retrieving stored insights from database...</p>
            </div>
          ) : storedInsightsList.length === 0 ? (
            <div className="card empty-state">
              <div className="empty-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path>
                </svg>
              </div>
              <h3>No stored insights found for this candidate</h3>
              <p>Generate resume improvements, career roles, or interview questions to automatically persist them.</p>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              {storedInsightsList.map((insight) => (
                <div key={insight.id} className="card">
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <span className="badge badge-primary">Insight #{insight.id}</span>
                      {insight.job_id && (
                        <span className="badge badge-neutral">Target Job: {insight.job_id}</span>
                      )}
                    </div>
                    <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      {insight.created_at ? new Date(insight.created_at).toLocaleString() : 'Saved record'}
                    </div>
                  </div>

                  {insight.improvement_suggestions && (
                    <div style={{ marginBottom: '0.75rem' }}>
                      <strong style={{ fontSize: '0.85rem' }}>Resume Suggestions:</strong>
                      <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                        {insight.improvement_suggestions.overall_assessment || 'Suggestions recorded.'}
                      </div>
                    </div>
                  )}

                  {insight.recommended_roles && (
                    <div style={{ marginBottom: '0.75rem' }}>
                      <strong style={{ fontSize: '0.85rem' }}>Recommended Roles:</strong>
                      <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                        {insight.recommended_roles.career_trajectory_summary ||
                          `${insight.recommended_roles.recommended_roles?.length || 0} role(s) suggested.`}
                      </div>
                    </div>
                  )}

                  {insight.interview_questions && (
                    <div>
                      <strong style={{ fontSize: '0.85rem' }}>Interview Prep:</strong>
                      <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                        {insight.interview_questions.technical_questions?.length || 0} technical,{' '}
                        {insight.interview_questions.behavioral_questions?.length || 0} behavioral questions saved.
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
