
const VIEW_METADATA = {
  dashboard: {
    title: 'Recruiter Dashboard',
    subtitle: 'High-level pipeline statistics, candidate evaluations & recruitment health',
  },
  resumes: {
    title: 'Resume Management',
    subtitle: 'Upload candidate documents (PDF/DOCX), parse structured data & manage talent',
  },
  jobs: {
    title: 'Job Postings',
    subtitle: 'Create vacancies, specify required skills & manage active openings',
  },
  matching: {
    title: 'Candidate Matching & Ranking',
    subtitle: 'Semantic SBERT similarity scoring, skill overlap analysis & job ranking',
  },
  genai: {
    title: 'GenAI Insights & Analysis',
    subtitle: 'Gemini-powered ATS compatibility, career roles & tailored interview prep',
  },
};

export default function Header({
  currentView,
  backendOnline,
  onRefresh,
  refreshing,
  activeResume,
  setMobileOpen,
}) {
  const meta = VIEW_METADATA[currentView] || VIEW_METADATA.dashboard;

  return (
    <header className="top-header">
      <div className="header-left">
        <button
          type="button"
          className="mobile-menu-toggle"
          aria-label="Toggle navigation menu"
          onClick={() => setMobileOpen((prev) => !prev)}
        >
          <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2">
            <line x1="3" y1="12" x2="21" y2="12"></line>
            <line x1="3" y1="6" x2="21" y2="6"></line>
            <line x1="3" y1="18" x2="21" y2="18"></line>
          </svg>
        </button>

        <div className="view-title-block">
          <h1>{meta.title}</h1>
          <div className="view-subtitle">{meta.subtitle}</div>
        </div>
      </div>

      <div className="header-right">
        {activeResume && (
          <div className="badge badge-primary" style={{ padding: '0.4rem 0.75rem' }}>
            <span>Active: <strong>#{activeResume.id}</strong> ({activeResume.filename})</span>
          </div>
        )}

        <div
          className={`health-status-badge ${backendOnline ? 'health-online' : 'health-offline'}`}
          title={backendOnline ? 'Backend API connection active' : 'Backend API connection offline'}
        >
          <span className="status-dot"></span>
          <span>{backendOnline ? 'API Connected' : 'API Offline'}</span>
        </div>

        {onRefresh && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={onRefresh}
            disabled={refreshing}
            title="Refresh data from server"
          >
            <svg
              viewBox="0 0 24 24"
              width="14"
              height="14"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              className={refreshing ? 'animate-spin' : ''}
            >
              <path d="M21.5 2v6h-6M21.34 15.57a10 10 0 1 1-.57-8.38l5.67-5.67" />
            </svg>
            <span>{refreshing ? 'Refreshing...' : 'Refresh'}</span>
          </button>
        )}
      </div>
    </header>
  );
}
