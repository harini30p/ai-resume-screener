import { useEffect, useState } from 'react';
import { getRecruiterStats } from '../api';

export default function DashboardView({ onNavigate }) {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadStats = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getRecruiterStats();
      setStats(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let ignore = false;
    async function fetchStats() {
      try {
        const data = await getRecruiterStats();
        if (!ignore) {
          setStats(data);
          setLoading(false);
        }
      } catch (err) {
        if (!ignore) {
          setError(err.message);
          setLoading(false);
        }
      }
    }
    fetchStats();
    return () => {
      ignore = true;
    };
  }, []);

  if (loading) {
    return (
      <div className="card loading-box">
        <div className="spinner"></div>
        <p>Fetching recruiter pipeline statistics...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="alert alert-error">
        <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2" style={{ flexShrink: 0 }}>
          <circle cx="12" cy="12" r="10"></circle>
          <line x1="12" y1="8" x2="12" y2="12"></line>
          <line x1="12" y1="16" x2="12.01" y2="16"></line>
        </svg>
        <div>
          <strong>Failed to load dashboard metrics:</strong> {error}
          <div style={{ marginTop: '0.5rem' }}>
            <button type="button" className="btn btn-secondary btn-sm" onClick={loadStats}>
              Retry Connection
            </button>
          </div>
        </div>
      </div>
    );
  }

  const hasData =
    stats &&
    (stats.total_jobs_posted > 0 ||
      stats.total_candidates_screened > 0 ||
      (stats.pipeline_status_breakdown && Object.keys(stats.pipeline_status_breakdown).length > 0));

  const pipelineEntries = stats?.pipeline_status_breakdown
    ? Object.entries(stats.pipeline_status_breakdown)
    : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Metrics Row */}
      <div className="metrics-grid">
        {/* Total Jobs */}
        <div className="metric-card">
          <div className="metric-info">
            <span className="metric-label">Total Jobs</span>
            <span className="metric-value">{stats?.total_jobs_posted ?? 0}</span>
            <span className="metric-sub">
              {stats?.active_jobs ?? 0} currently active
            </span>
          </div>
          <div className="metric-icon-box metric-icon-blue">
            <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="2">
              <rect x="2" y="7" width="20" height="14" rx="2" ry="2"></rect>
              <path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"></path>
            </svg>
          </div>
        </div>

        {/* Active Openings */}
        <div className="metric-card">
          <div className="metric-info">
            <span className="metric-label">Active Vacancies</span>
            <span className="metric-value">{stats?.active_jobs ?? 0}</span>
            <span className="metric-sub">Open for applications</span>
          </div>
          <div className="metric-icon-box metric-icon-green">
            <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="10"></circle>
              <polyline points="12 6 12 12 14 14"></polyline>
            </svg>
          </div>
        </div>

        {/* Candidates Screened */}
        <div className="metric-card">
          <div className="metric-info">
            <span className="metric-label">Candidates Screened</span>
            <span className="metric-value">{stats?.total_candidates_screened ?? 0}</span>
            <span className="metric-sub">Evaluated through M2 pipeline</span>
          </div>
          <div className="metric-icon-box metric-icon-purple">
            <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"></path>
              <circle cx="9" cy="7" r="4"></circle>
              <path d="M22 21v-2a4 4 0 0 0-3-3.87"></path>
              <path d="M16 3.13a4 4 0 0 1 0 7.75"></path>
            </svg>
          </div>
        </div>

        {/* Average Candidate Similarity */}
        <div className="metric-card">
          <div className="metric-info">
            <span className="metric-label">Avg Similarity</span>
            <span className="metric-value">
              {stats?.average_candidate_similarity !== undefined
                ? Number(stats.average_candidate_similarity).toFixed(4)
                : '0.0000'}
            </span>
            <span className="metric-sub">Cosine embedding similarity</span>
          </div>
          <div className="metric-icon-box metric-icon-amber">
            <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="2">
              <line x1="18" y1="20" x2="18" y2="10"></line>
              <line x1="12" y1="20" x2="12" y2="4"></line>
              <line x1="6" y1="20" x2="6" y2="14"></line>
            </svg>
          </div>
        </div>
      </div>

      {/* Main Dashboard Content */}
      {!hasData ? (
        <div className="card empty-state">
          <div className="empty-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <rect x="2" y="3" width="20" height="14" rx="2" ry="2"></rect>
              <line x1="8" y1="21" x2="16" y2="21"></line>
              <line x1="12" y1="17" x2="12" y2="21"></line>
            </svg>
          </div>
          <h3>No recruitment activity recorded yet</h3>
          <p>
            Your database currently has no candidate resumes or job postings. Upload a resume or create your first job posting to see live pipeline statistics.
          </p>
          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', justifyContent: 'center' }}>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('resumes')}>
              Upload First Resume
            </button>
            <button type="button" className="btn btn-secondary" onClick={() => onNavigate('jobs')}>
              Post New Job
            </button>
          </div>
        </div>
      ) : (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: '1.5rem' }}>
          {/* Pipeline Status Breakdown Card */}
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <h2>Pipeline Status Breakdown</h2>
                <div className="card-subtitle">Distribution of candidate evaluation statuses</div>
              </div>
            </div>

            {pipelineEntries.length === 0 ? (
              <div style={{ padding: '1.5rem', textAlign: 'center', color: 'var(--text-muted)' }}>
                No candidate evaluations have been recorded yet.
              </div>
            ) : (
              <div className="table-responsive">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Status Stage</th>
                      <th style={{ textAlign: 'right' }}>Candidate Count</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pipelineEntries.map(([statusKey, count]) => (
                      <tr key={statusKey}>
                        <td>
                          <span className="badge badge-primary" style={{ textTransform: 'capitalize' }}>
                            {statusKey}
                          </span>
                        </td>
                        <td style={{ textAlign: 'right', fontWeight: 700 }}>{count}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Quick Actions & Platform Workflow */}
          <div className="card">
            <div className="card-header">
              <div className="card-title-group">
                <h2>Recruiter Quick Actions</h2>
                <div className="card-subtitle">Core recruitment workflow shortcuts</div>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              <div
                style={{
                  padding: '1rem',
                  border: '1px solid var(--card-border)',
                  borderRadius: 'var(--radius-md)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  backgroundColor: '#ffffff',
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.95rem' }}>Upload New Resumes</div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                    Process candidate PDF/DOCX via M1 NLP parsing pipeline
                  </div>
                </div>
                <button type="button" className="btn btn-outline-primary btn-sm" onClick={() => onNavigate('resumes')}>
                  Go to Resumes &rarr;
                </button>
              </div>

              <div
                style={{
                  padding: '1rem',
                  border: '1px solid var(--card-border)',
                  borderRadius: 'var(--radius-md)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  backgroundColor: '#ffffff',
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.95rem' }}>Post Job Description</div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                    Create active openings with required technical competencies
                  </div>
                </div>
                <button type="button" className="btn btn-outline-primary btn-sm" onClick={() => onNavigate('jobs')}>
                  Manage Jobs &rarr;
                </button>
              </div>

              <div
                style={{
                  padding: '1rem',
                  border: '1px solid var(--card-border)',
                  borderRadius: 'var(--radius-md)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  backgroundColor: '#ffffff',
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.95rem' }}>Run Candidate Matching</div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                    Screen candidate against jobs using M2 SBERT embeddings
                  </div>
                </div>
                <button type="button" className="btn btn-outline-primary btn-sm" onClick={() => onNavigate('matching')}>
                  Match Candidates &rarr;
                </button>
              </div>

              <div
                style={{
                  padding: '1rem',
                  border: '1px solid var(--card-border)',
                  borderRadius: 'var(--radius-md)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  backgroundColor: '#ffffff',
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.95rem' }}>Gemini GenAI Insights</div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                    ATS compatibility, career trajectory & interview questions
                  </div>
                </div>
                <button type="button" className="btn btn-accent btn-sm" onClick={() => onNavigate('genai')}>
                  View Insights &rarr;
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
