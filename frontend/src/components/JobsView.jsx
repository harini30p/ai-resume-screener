import { useEffect, useState } from 'react';
import { createJob, getJobs } from '../api';

const DEFAULT_CATEGORIES = [
  'Engineering',
  'Data & AI',
  'Product',
  'Design',
  'Marketing',
  'Sales',
  'Human Resources',
  'Finance',
];

export default function JobsView({ onNavigate }) {
  const [jobs, setJobs] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [activeOnly, setActiveOnly] = useState(false);

  // New Job Modal state
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState(null);
  const [formSuccess, setFormSuccess] = useState(null);

  // Form Fields
  const [jobTitle, setJobTitle] = useState('');
  const [category, setCategory] = useState('Engineering');
  const [customCategory, setCustomCategory] = useState('');
  const [jobDescription, setJobDescription] = useState('');
  const [skillsInput, setSkillsInput] = useState('');
  const [skillsList, setSkillsList] = useState([]);
  const [isActive, setIsActive] = useState(true);

  const loadJobs = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getJobs(activeOnly);
      setJobs(data || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let ignore = false;
    async function fetchJobs() {
      try {
        const data = await getJobs(activeOnly);
        if (!ignore) {
          setJobs(data || []);
          setLoading(false);
        }
      } catch (err) {
        if (!ignore) {
          setError(err.message);
          setLoading(false);
        }
      }
    }
    fetchJobs();
    return () => {
      ignore = true;
    };
  }, [activeOnly]);

  const handleAddSkill = () => {
    const trimmed = skillsInput.trim();
    if (!trimmed) return;
    const items = trimmed.split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
    const updated = Array.from(new Set([...skillsList, ...items]));
    setSkillsList(updated);
    setSkillsInput('');
  };

  const handleRemoveSkill = (skillToRemove) => {
    setSkillsList(skillsList.filter((s) => s !== skillToRemove));
  };

  const handleCreateJob = async (e) => {
    e.preventDefault();
    setFormError(null);
    setFormSuccess(null);

    if (!jobTitle.trim()) {
      setFormError('Job Title is required.');
      return;
    }
    if (!jobDescription.trim()) {
      setFormError('Job Description is required.');
      return;
    }

    let finalSkills = [...skillsList];
    if (skillsInput.trim()) {
      const extra = skillsInput.split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
      finalSkills = Array.from(new Set([...finalSkills, ...extra]));
    }

    const finalCategory = category === 'Other' ? customCategory.trim() || 'General' : category;

    setSubmitting(true);
    try {
      const payload = {
        job_title: jobTitle.trim(),
        category: finalCategory,
        job_description: jobDescription.trim(),
        required_skills: finalSkills,
        is_active: Boolean(isActive),
      };

      const newJob = await createJob(payload);
      setFormSuccess(`Job "${newJob.job_title}" created successfully!`);
      setJobTitle('');
      setJobDescription('');
      setSkillsInput('');
      setSkillsList([]);
      setIsActive(true);
      setIsModalOpen(false);
      await loadJobs();
    } catch (err) {
      setFormError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Top Action Bar */}
      <div className="card" style={{ padding: '1.25rem 1.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
          <div>
            <h2 style={{ fontSize: '1.2rem', fontWeight: 800 }}>Job Postings ({jobs.length})</h2>
            <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              Define vacancies, skills, and categories for algorithmic screening
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.85rem', cursor: 'pointer', fontWeight: 600 }}>
              <input
                type="checkbox"
                checked={activeOnly}
                onChange={(e) => setActiveOnly(e.target.checked)}
              />
              <span>Show Active Only</span>
            </label>

            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={loadJobs}
              disabled={loading}
            >
              Refresh
            </button>

            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setIsModalOpen(true)}
            >
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2.5">
                <line x1="12" y1="5" x2="12" y2="19"></line>
                <line x1="5" y1="12" x2="19" y2="12"></line>
              </svg>
              <span>Post New Job</span>
            </button>
          </div>
        </div>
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

      {formSuccess && (
        <div className="alert alert-success">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
            <polyline points="22 4 12 14.01 9 11.01"></polyline>
          </svg>
          <div>{formSuccess}</div>
        </div>
      )}

      {/* Jobs Table Card */}
      <div className="card">
        {loading ? (
          <div className="loading-box">
            <div className="spinner"></div>
            <p>Loading job postings...</p>
          </div>
        ) : jobs.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                <rect x="2" y="7" width="20" height="14" rx="2" ry="2"></rect>
                <path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"></path>
              </svg>
            </div>
            <h3>No job postings available</h3>
            <p>Create your first job description to start candidate matching and AI interview generation.</p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setIsModalOpen(true)}
            >
              Post First Job
            </button>
          </div>
        ) : (
          <div className="table-responsive">
            <table className="data-table">
              <thead>
                <tr>
                  <th style={{ width: '130px' }}>Job ID</th>
                  <th>Title & Category</th>
                  <th>Required Competencies</th>
                  <th style={{ width: '100px' }}>Status</th>
                  <th style={{ width: '150px', textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => (
                  <tr key={job.id}>
                    <td>
                      <code style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                        {job.id}
                      </code>
                    </td>
                    <td>
                      <div style={{ fontWeight: 700, fontSize: '0.95rem', color: 'var(--text-primary)' }}>
                        {job.job_title}
                      </div>
                      <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                        Category: <strong>{job.category || 'General'}</strong>
                      </div>
                    </td>
                    <td>
                      {Array.isArray(job.required_skills) && job.required_skills.length > 0 ? (
                        <div className="skills-wrap" style={{ maxWidth: '420px' }}>
                          {job.required_skills.map((skill, idx) => (
                            <span key={idx} className="skill-tag">
                              {skill}
                            </span>
                          ))}
                        </div>
                      ) : (
                        <span style={{ color: 'var(--text-light)', fontSize: '0.8rem' }}>No skills tagged</span>
                      )}
                    </td>
                    <td>
                      <span className={`badge ${job.is_active ? 'badge-success' : 'badge-neutral'}`}>
                        {job.is_active ? 'Active' : 'Inactive'}
                      </span>
                    </td>
                    <td style={{ textAlign: 'right' }}>
                      <button
                        type="button"
                        className="btn btn-outline-primary btn-sm"
                        onClick={() => {
                          if (onNavigate) onNavigate('matching', { selectedJobId: job.id });
                        }}
                        title="Match candidates against this job"
                      >
                        Screen &rarr;
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Post Job Modal */}
      {isModalOpen && (
        <div className="modal-backdrop" onClick={() => !submitting && setIsModalOpen(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <form onSubmit={handleCreateJob}>
              <div className="modal-header">
                <div>
                  <h3 style={{ fontSize: '1.25rem', fontWeight: 800 }}>Create New Job Posting</h3>
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                    Add vacancy details and competencies for semantic matching
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => setIsModalOpen(false)}
                  disabled={submitting}
                >
                  ✕
                </button>
              </div>

              <div className="modal-body">
                {formError && (
                  <div className="alert alert-error">
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2">
                      <circle cx="12" cy="12" r="10"></circle>
                      <line x1="12" y1="8" x2="12" y2="12"></line>
                    </svg>
                    <div>{formError}</div>
                  </div>
                )}

                <div className="form-group">
                  <label htmlFor="job-title-input">Job Title *</label>
                  <input
                    id="job-title-input"
                    type="text"
                    required
                    placeholder="e.g. Senior Backend Engineer"
                    value={jobTitle}
                    onChange={(e) => setJobTitle(e.target.value)}
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="job-category-select">Category</label>
                  <select
                    id="job-category-select"
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                  >
                    {DEFAULT_CATEGORIES.map((cat) => (
                      <option key={cat} value={cat}>
                        {cat}
                      </option>
                    ))}
                    <option value="Other">Other / Custom</option>
                  </select>
                </div>

                {category === 'Other' && (
                  <div className="form-group">
                    <label htmlFor="custom-category-input">Custom Category Name</label>
                    <input
                      id="custom-category-input"
                      type="text"
                      placeholder="e.g. DevOps & Cloud"
                      value={customCategory}
                      onChange={(e) => setCustomCategory(e.target.value)}
                    />
                  </div>
                )}

                <div className="form-group">
                  <label htmlFor="job-desc-textarea">Job Description *</label>
                  <textarea
                    id="job-desc-textarea"
                    rows={5}
                    required
                    placeholder="Detail the core duties, architectural responsibilities, and qualifications..."
                    value={jobDescription}
                    onChange={(e) => setJobDescription(e.target.value)}
                  ></textarea>
                  <div className="form-hint">
                    Used by the M2 SBERT semantic encoder to measure vector similarity with candidate experience.
                  </div>
                </div>

                <div className="form-group">
                  <label htmlFor="skills-input">Required Skills</label>
                  <div style={{ display: 'flex', gap: '0.5rem' }}>
                    <input
                      id="skills-input"
                      type="text"
                      placeholder="e.g. python, fastapi, docker, postgresql"
                      value={skillsInput}
                      onChange={(e) => setSkillsInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          handleAddSkill();
                        }
                      }}
                    />
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={handleAddSkill}
                    >
                      Add
                    </button>
                  </div>
                  <div className="form-hint">
                    Press Enter or separate with commas to add multiple skills.
                  </div>

                  {skillsList.length > 0 && (
                    <div className="skills-wrap" style={{ marginTop: '0.75rem' }}>
                      {skillsList.map((skill, idx) => (
                        <span
                          key={idx}
                          className="skill-tag"
                          style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}
                        >
                          {skill}
                          <button
                            type="button"
                            onClick={() => handleRemoveSkill(skill)}
                            style={{
                              background: 'transparent',
                              border: 'none',
                              color: 'inherit',
                              cursor: 'pointer',
                              padding: 0,
                              fontWeight: 800,
                            }}
                            title="Remove skill"
                          >
                            ✕
                          </button>
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div className="form-group" style={{ marginTop: '1rem' }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={isActive}
                      onChange={(e) => setIsActive(e.target.checked)}
                    />
                    <span>Active vacancy (visible for screening & candidate ranking)</span>
                  </label>
                </div>
              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setIsModalOpen(false)}
                  disabled={submitting}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={submitting}
                >
                  {submitting ? 'Creating Posting...' : 'Publish Job Posting'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
