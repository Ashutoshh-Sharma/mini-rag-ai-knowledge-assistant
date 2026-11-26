const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, "") ||
  "http://127.0.0.1:8000";

export { API_BASE_URL };

async function extractErrorMessage(response, fallbackMessage) {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
    if (Array.isArray(body?.detail) && body.detail.length > 0) {
      return body.detail
        .map((item) => item?.msg || "Validation error")
        .join(" ");
    }
  } catch {
    // Response body is not JSON; fall through to fallback message.
  }
  return `${fallbackMessage} (HTTP ${response.status})`;
}

export async function fetchHealth(signal) {
  const response = await fetch(`${API_BASE_URL}/api/health`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });

  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }

  return response.json();
}

export async function fetchSystemStatus(signal) {
  const response = await fetch(`${API_BASE_URL}/api/system/status`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });

  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Failed to load system configuration")
    );
  }

  return response.json();
}

export async function fetchDocuments(signal) {
  const response = await fetch(`${API_BASE_URL}/api/documents`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });

  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Failed to load documents")
    );
  }

  return response.json();
}

export async function ingestTextDocument({ title, text }) {
  const response = await fetch(`${API_BASE_URL}/api/documents/ingest`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({ title, text }),
  });

  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Failed to ingest text document")
    );
  }

  return response.json();
}

export async function uploadPdfDocument({ file, title }) {
  const formData = new FormData();
  formData.append("file", file);
  if (title && title.trim()) {
    formData.append("title", title.trim());
  }

  const response = await fetch(`${API_BASE_URL}/api/documents/upload`, {
    method: "POST",
    headers: { Accept: "application/json" },
    body: formData,
  });

  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Failed to upload PDF document")
    );
  }

  return response.json();
}

export async function deleteDocument(documentId) {
  const response = await fetch(
    `${API_BASE_URL}/api/documents/${encodeURIComponent(documentId)}`,
    {
      method: "DELETE",
      headers: { Accept: "application/json" },
    }
  );

  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Failed to delete document")
    );
  }

  return response.json();
}

export async function queryChat({ question, topK }, signal) {
  const payload = { question };
  if (typeof topK === "number" && Number.isFinite(topK)) {
    payload.top_k = topK;
  }

  const response = await fetch(`${API_BASE_URL}/api/chat/query`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Failed to generate grounded answer")
    );
  }

  return response.json();
}

export async function searchRetrieval({ question, topK }, signal) {
  const payload = { question };
  if (typeof topK === "number" && Number.isFinite(topK)) {
    payload.top_k = topK;
  }

  const response = await fetch(`${API_BASE_URL}/api/retrieval/search`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Failed to retrieve document chunks")
    );
  }

  return response.json();
}
