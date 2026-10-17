import { useEffect, useRef, useState } from 'react';
import { getResumes, uploadResume } from '../api';

export default function ResumesView({
  activeResume,
  setActiveResume,
  onNavigate,
}) {
  const [resumes, setResumes] = useState([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);
  const [uploadSuccess, setUploadSuccess] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [selectedDetails, setSelectedDetails] = useState(null);

  const fileInputRef = useRef(null);

  const loadResumes = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getResumes(0, 100);
      setResumes(data || []);
      if (!activeResume && data && data.length > 0) {
        setActiveResume(data[0]);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let ignore = false;
    async function fetchResumes() {
      try {
        const data = await getResumes(0, 100);
        if (!ignore) {
          setResumes(data || []);
          if (!activeResume && data && data.length > 0) {
            setActiveResume(data[0]);
          }
          setLoading(false);
        }
      } catch (err) {
        if (!ignore) {
          setError(err.message);
          setLoading(false);
        }
      }
    }
    fetchResumes();
    return () => {
      ignore = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleFile = async (file) => {
    if (!file) return;

    const ext = file.name.split('.').pop().toLowerCase();
    if (ext !== 'pdf' && ext !== 'docx') {
      setError(`Invalid file type (.${ext}). Only PDF and DOCX files are supported.`);
      return;
    }

    if (file.size === 0) {
      setError('Selected file is empty. Please select a valid document.');
      return;
    }

    setUploading(true);
    setError(null);
    setUploadSuccess(null);

    try {
      const uploaded = await uploadResume(file);
      setUploadSuccess(`Successfully uploaded and parsed "${uploaded.filename}" (ID: #${uploaded.id})`);
      setActiveResume(uploaded);
      await loadResumes();
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  // Safe helper to extract skills from parsed_data
  const getSkillsFromResume = (resume) => {
    if (!resume || !resume.parsed_data) return [];
    const pd = resume.parsed_data;
    if (Array.isArray(pd.extracted_skills)) return pd.extracted_skills;
    if (Array.isArray(pd.skills)) return pd.skills;
    if (pd.skills && typeof pd.skills === 'object') {
      return Object.values(pd.skills).flat().filter((s) => typeof s === 'string');
    }
    return [];
  };

  const formatDate = (isoStr) => {
    if (!isoStr) return 'N/A';
    try {
      const d = new Date(isoStr);
      return d.toLocaleDateString(undefined, {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch {
      return String(isoStr);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Upload Dropzone Card */}
      <div className="card">
        <div className="card-header">
          <div className="card-title-group">
            <h2>Upload Candidate Resume</h2>
            <div className="card-subtitle">
              Supported formats: PDF (.pdf) and Microsoft Word (.docx). Processed via M1 NLP parsing pipeline.
            </div>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={loadResumes}
            disabled={loading}
          >
            Refresh List
          </button>
        </div>

        {error && (
          <div className="alert alert-error">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="10"></circle>
              <line x1="12" y1="8" x2="12" y2="12"></line>
              <line x1="12" y1="16" x2="12.01" y2="16"></line>
            </svg>
            <div>{error}</div>
          </div>
        )}

        {uploadSuccess && (
          <div className="alert alert-success">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
              <polyline points="22 4 12 14.01 9 11.01"></polyline>
            </svg>
            <div>{uploadSuccess}</div>
          </div>
        )}

        <div
          className={`upload-dropzone ${dragActive ? 'drag-active' : ''}`}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            style={{ display: 'none' }}
            onChange={(e) => {
              if (e.target.files?.[0]) handleFile(e.target.files[0]);
            }}
          />

          <div className="upload-icon-circle">
            {uploading ? (
              <div className="spinner" style={{ width: '28px', height: '28px' }}></div>
            ) : (
              <svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                <polyline points="17 8 12 3 7 8"></polyline>
                <line x1="12" y1="3" x2="12" y2="15"></line>
              </svg>
            )}
          </div>

          <div className="upload-title">
            {uploading ? 'Parsing and extracting resume contents...' : 'Click or drag & drop resume file here'}
          </div>
          <div className="upload-hint">
            PDF or DOCX documents up to 10MB. Text extraction and skill tagging happen automatically.
          </div>
        </div>
      </div>

      {/* Resumes List Table */}
      <div className="card">
        <div className="card-header">
          <div className="card-title-group">
            <h2>Candidate Resumes ({resumes.length})</h2>
            <div className="card-subtitle">
              Select an active candidate to run matching evaluations and GenAI career insights
            </div>
          </div>
        </div>

        {loading ? (
          <div className="loading-box">
            <div className="spinner"></div>
            <p>Loading candidate documents...</p>
          </div>
        ) : resumes.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                <polyline points="14 2 14 8 20 8"></polyline>
              </svg>
            </div>
            <h3>No resumes found</h3>
            <p>Upload candidate PDF or DOCX files above to populate the recruitment database.</p>
          </div>
        ) : (
          <div className="table-responsive">
            <table className="data-table">
              <thead>
                <tr>
                  <th style={{ width: '80px' }}>ID</th>
                  <th>Filename & Summary</th>
                  <th>Extracted Skills</th>
                  <th>Uploaded Date</th>
                  <th style={{ width: '220px', textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {resumes.map((item) => {
                  const isActive = activeResume?.id === item.id;
                  const skills = getSkillsFromResume(item);
                  const summary = item.parsed_data?.summary || 'No summary extracted';

                  return (
                    <tr key={item.id} className={isActive ? 'selected-row' : ''}>
                      <td>
                        <span style={{ fontWeight: 700, color: 'var(--text-secondary)' }}>
                          #{item.id}
                        </span>
                      </td>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          <span style={{ fontWeight: 700, color: 'var(--text-primary)' }}>
                            {item.filename}
                          </span>
                          {isActive && (
                            <span className="badge badge-success">Active Candidate</span>
                          )}
                        </div>
                        <div
                          style={{
                            fontSize: '0.8rem',
                            color: 'var(--text-muted)',
                            marginTop: '0.2rem',
                            maxWidth: '460px',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                          title={summary}
                        >
                          {summary}
                        </div>
                      </td>
                      <td>
                        {skills.length > 0 ? (
                          <div className="skills-wrap" style={{ maxWidth: '360px' }}>
                            {skills.slice(0, 5).map((skill, idx) => (
                              <span key={idx} className="skill-tag">
                                {skill}
                              </span>
                            ))}
                            {skills.length > 5 && (
                              <span className="badge badge-neutral">+{skills.length - 5} more</span>
                            )}
                          </div>
                        ) : (
                          <span style={{ color: 'var(--text-light)', fontSize: '0.78rem' }}>None</span>
                        )}
                      </td>
                      <td style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                        {formatDate(item.uploaded_at)}
                      </td>
                      <td style={{ textAlign: 'right' }}>
                        <div style={{ display: 'flex', gap: '0.4rem', justifyContent: 'flex-end', flexWrap: 'wrap' }}>
                          {!isActive && (
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              onClick={() => setActiveResume(item)}
                              title="Set as global active resume"
                            >
                              Select
                            </button>
                          )}
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => setSelectedDetails(item)}
                            title="Inspect parsed resume data"
                          >
                            Details
                          </button>
                          <button
                            type="button"
                            className="btn btn-outline-primary btn-sm"
                            onClick={() => {
                              setActiveResume(item);
                              if (onNavigate) onNavigate('matching');
                            }}
                            title="Match against job postings"
                          >
                            Match
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Candidate Details Modal */}
      {selectedDetails && (
        <div className="modal-backdrop" onClick={() => setSelectedDetails(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3 style={{ fontSize: '1.2rem', fontWeight: 800 }}>
                  Resume #{selectedDetails.id} - {selectedDetails.filename}
                </h3>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  Uploaded on {formatDate(selectedDetails.uploaded_at)}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setSelectedDetails(null)}
              >
                ✕
              </button>
            </div>

            <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              <div>
                <h4 style={{ fontSize: '0.9rem', textTransform: 'uppercase', color: 'var(--text-secondary)', marginBottom: '0.4rem' }}>
                  Professional Summary
                </h4>
                <div style={{ padding: '0.75rem', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-md)', fontSize: '0.88rem', border: '1px solid var(--card-border)' }}>
                  {selectedDetails.parsed_data?.summary || 'No summary parsed.'}
                </div>
              </div>

              <div>
                <h4 style={{ fontSize: '0.9rem', textTransform: 'uppercase', color: 'var(--text-secondary)', marginBottom: '0.4rem' }}>
                  Extracted Skills ({getSkillsFromResume(selectedDetails).length})
                </h4>
                <div className="skills-wrap">
                  {getSkillsFromResume(selectedDetails).map((skill, idx) => (
                    <span key={idx} className="skill-tag" style={{ fontSize: '0.8rem', padding: '0.3rem 0.6rem' }}>
                      {skill}
                    </span>
                  ))}
                </div>
              </div>

              {Array.isArray(selectedDetails.parsed_data?.experience) && selectedDetails.parsed_data.experience.length > 0 && (
                <div>
                  <h4 style={{ fontSize: '0.9rem', textTransform: 'uppercase', color: 'var(--text-secondary)', marginBottom: '0.4rem' }}>
                    Work Experience
                  </h4>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                    {selectedDetails.parsed_data.experience.map((exp, idx) => (
                      <div key={idx} style={{ padding: '0.75rem', backgroundColor: '#ffffff', border: '1px solid var(--card-border)', borderRadius: 'var(--radius-md)' }}>
                        <div style={{ fontWeight: 700, fontSize: '0.9rem' }}>
                          {exp.title || 'Role'} {exp.company ? `@ ${exp.company}` : ''}
                        </div>
                        {Array.isArray(exp.responsibilities) && exp.responsibilities.length > 0 && (
                          <ul style={{ margin: '0.4rem 0 0 1.25rem', padding: 0, fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                            {exp.responsibilities.map((resp, rIdx) => (
                              <li key={rIdx}>{resp}</li>
                            ))}
                          </ul>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {selectedDetails.raw_text && (
                <div>
                  <h4 style={{ fontSize: '0.9rem', textTransform: 'uppercase', color: 'var(--text-secondary)', marginBottom: '0.4rem' }}>
                    Raw Extracted Text Sample
                  </h4>
                  <pre
                    style={{
                      maxHeight: '180px',
                      overflowY: 'auto',
                      backgroundColor: '#f1f5f9',
                      padding: '0.75rem',
                      borderRadius: 'var(--radius-md)',
                      fontSize: '0.75rem',
                      fontFamily: 'var(--font-mono)',
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                    }}
                  >
                    {selectedDetails.raw_text.slice(0, 1200)}...
                  </pre>
                </div>
              )}
            </div>

            <div className="modal-footer">
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setSelectedDetails(null)}
              >
                Close
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => {
                  setActiveResume(selectedDetails);
                  setSelectedDetails(null);
                  if (onNavigate) onNavigate('matching');
                }}
              >
                Set Active & Match &rarr;
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
