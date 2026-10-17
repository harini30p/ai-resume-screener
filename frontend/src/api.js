/**
 * API client for AI Resume Screener FastAPI backend.
 * Base URL defaults to http://localhost:8000/api/v1 and can be overridden via VITE_API_BASE_URL.
 */

const rawBaseUrl = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1';
export const API_BASE_URL = rawBaseUrl.replace(/\/+$/, '');

// Backend host root for health check (e.g., http://localhost:8000)
export const BACKEND_ROOT_URL = API_BASE_URL.replace(/\/api\/v1\/?$/, '');

/**
 * Custom error class capturing HTTP status codes and detail messages.
 */
export class ApiError extends Error {
  constructor(message, status = 0, data = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

/**
 * Parse response data safely, extracting standard FastAPI error details.
 */
async function parseResponse(res) {
  const contentType = res.headers.get('content-type') || '';
  let data;

  if (contentType.includes('application/json')) {
    try {
      data = await res.json();
    } catch {
      data = null;
    }
  } else {
    data = await res.text();
  }

  if (!res.ok) {
    let message = `Request failed with status ${res.status}`;
    if (data && typeof data === 'object' && data.detail) {
      if (typeof data.detail === 'string') {
        message = data.detail;
      } else if (Array.isArray(data.detail)) {
        message = data.detail.map((err) => err.msg || JSON.stringify(err)).join(', ');
      } else {
        message = JSON.stringify(data.detail);
      }
    } else if (typeof data === 'string' && data.trim()) {
      message = data;
    }
    throw new ApiError(message, res.status, data);
  }

  return data;
}

/**
 * Handle network or client-side errors with actionable advice.
 */
function handleNetworkError(err) {
  if (err instanceof ApiError) {
    throw err;
  }
  const errorMsg =
    err?.message === 'Failed to fetch' || err?.name === 'TypeError'
      ? `Cannot connect to backend at ${API_BASE_URL}. Ensure the FastAPI server is running (e.g. uvicorn backend.main:app --reload).`
      : err?.message || 'Unknown network error';
  throw new ApiError(errorMsg, 0, null);
}

/**
 * Send standard JSON HTTP request.
 */
async function requestJson(endpoint, options = {}) {
  const url = `${API_BASE_URL}${endpoint}`;
  const headers = {
    Accept: 'application/json',
    ...(options.headers || {}),
  };

  if (options.body && !(options.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
  }

  try {
    const res = await fetch(url, {
      ...options,
      headers,
    });
    return await parseResponse(res);
  } catch (err) {
    handleNetworkError(err);
  }
}

// ---------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------
export async function checkBackendHealth() {
  try {
    const res = await fetch(`${BACKEND_ROOT_URL}/health`, {
      headers: { Accept: 'application/json' },
    });
    return res.ok;
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------------------
// Dashboard
// ---------------------------------------------------------------------------
export async function getRecruiterStats() {
  return requestJson('/dashboard/recruiter-stats');
}

// ---------------------------------------------------------------------------
// Resumes
// ---------------------------------------------------------------------------
export async function getResumes(skip = 0, limit = 50) {
  return requestJson(`/resumes?skip=${skip}&limit=${limit}`);
}

export async function getResume(resumeId) {
  return requestJson(`/resumes/${resumeId}`);
}

export async function uploadResume(file) {
  const url = `${API_BASE_URL}/resumes/upload`;
  const formData = new FormData();
  formData.append('file', file);

  try {
    // Note: Do not set Content-Type header so the browser sets the correct multipart boundary
    const res = await fetch(url, {
      method: 'POST',
      body: formData,
      headers: {
        Accept: 'application/json',
      },
    });
    return await parseResponse(res);
  } catch (err) {
    handleNetworkError(err);
  }
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------
export async function getJobs(activeOnly = false) {
  return requestJson(`/jobs?active_only=${activeOnly}`);
}

export async function getJob(jobId) {
  return requestJson(`/jobs/${encodeURIComponent(jobId)}`);
}

export async function createJob(jobData) {
  return requestJson('/jobs', {
    method: 'POST',
    body: JSON.stringify(jobData),
  });
}

// ---------------------------------------------------------------------------
// Candidate Matching & Ranking
// ---------------------------------------------------------------------------
export async function screenCandidate({ resume_id, job_id, persist = true }) {
  return requestJson('/matching/screen-candidate', {
    method: 'POST',
    body: JSON.stringify({
      resume_id: Number(resume_id),
      job_id: String(job_id),
      persist: Boolean(persist),
    }),
  });
}

export async function rankJobsForResume({ resume_id, top_k = 10, category = null }) {
  const body = {
    resume_id: Number(resume_id),
    top_k: Number(top_k),
  };
  if (category) {
    body.category = category;
  }
  return requestJson('/matching/rank-jobs-for-resume', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

// ---------------------------------------------------------------------------
// GenAI Insights
// ---------------------------------------------------------------------------
export async function getResumeImprovements({ resume_id }) {
  return requestJson('/genai/resume-improvements', {
    method: 'POST',
    body: JSON.stringify({ resume_id: Number(resume_id) }),
  });
}

export async function getRecommendedRoles({ resume_id }) {
  return requestJson('/genai/recommended-roles', {
    method: 'POST',
    body: JSON.stringify({ resume_id: Number(resume_id) }),
  });
}

export async function getInterviewQuestions({ resume_id, job_id }) {
  return requestJson('/genai/interview-questions', {
    method: 'POST',
    body: JSON.stringify({
      resume_id: Number(resume_id),
      job_id: String(job_id),
    }),
  });
}

export async function getStoredInsights(resumeId, jobId = null) {
  let url = `/genai/insights/${resumeId}`;
  if (jobId) {
    url += `?job_id=${encodeURIComponent(jobId)}`;
  }
  return requestJson(url);
}
