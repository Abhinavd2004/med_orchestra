// Small fetch wrapper for the MedOrchestrate FastAPI backend.
// Every function throws an Error with a human-readable `.message` on
// failure (network error, 4xx, 5xx) so callers can show it directly.

const API_BASE = "http://localhost:8000";

async function handleResponse(response) {
  if (response.ok) {
    return response.json();
  }

  let detail = `Request failed with status ${response.status}`;
  try {
    const body = await response.json();
    if (body && body.detail) {
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    }
  } catch {
    // Response body wasn't JSON (e.g. a raw 500 page) -- keep the generic message.
  }

  const error = new Error(detail);
  error.status = response.status;
  throw error;
}

async function safeFetch(input, init) {
  try {
    return await fetch(input, init);
  } catch {
    throw new Error("Could not reach the server. Is the backend running?");
  }
}

/** POST /diagnose with a multipart/form-data FormData body. */
export async function submitCase(formData) {
  const response = await safeFetch(`${API_BASE}/diagnose`, {
    method: "POST",
    body: formData,
  });
  return handleResponse(response);
}

/** GET /diagnose/{case_id} */
export async function getDiagnosis(caseId) {
  const response = await safeFetch(`${API_BASE}/diagnose/${encodeURIComponent(caseId)}`);
  return handleResponse(response);
}

/** POST /review/{case_id} with { decision, annotation, reviewer }. */
export async function submitReview(caseId, review) {
  const response = await safeFetch(`${API_BASE}/review/${encodeURIComponent(caseId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(review),
  });
  return handleResponse(response);
}
