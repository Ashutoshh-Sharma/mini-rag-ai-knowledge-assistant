import { useId } from "react";

function formatTimestamp(isoString) {
  try {
    return new Date(isoString).toLocaleString();
  } catch {
    return isoString;
  }
}

export function DocumentList({
  documents,
  isLoading,
  error,
  feedback,
  deletingId,
  onRefresh,
  onDelete,
}) {
  const headingId = useId();

  return (
    <section
      aria-labelledby={headingId}
      className="rounded-xl border border-zinc-200 bg-white p-6 shadow-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-200 pb-4">
        <div>
          <h2 id={headingId} className="text-base font-semibold text-zinc-900">
            Ingested Documents ({documents.length})
          </h2>
          <p className="mt-0.5 text-sm text-zinc-600">
            Indexed knowledge sources stored with chunk metadata.
          </p>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={isLoading}
          className="min-h-10 rounded-lg border border-zinc-300 bg-white px-3.5 py-2 text-sm font-medium text-zinc-800 shadow-xs transition hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isLoading ? "Refreshing..." : "Refresh List"}
        </button>
      </div>

      {feedback && (
        <div
          role="status"
          aria-live="polite"
          className={`mt-4 rounded-lg border px-4 py-3 text-sm ${
            feedback.type === "success"
              ? "border-emerald-300 bg-emerald-50 text-emerald-900"
              : "border-rose-300 bg-rose-50 text-rose-900"
          }`}
        >
          <span className="font-semibold">
            {feedback.type === "success" ? "Success: " : "Error: "}
          </span>
          {feedback.message}
        </div>
      )}

      {isLoading ? (
        <div className="flex items-center gap-3 py-8 text-sm text-zinc-600">
          <progress
            aria-label="Loading ingested documents"
            className="loading-spinner"
          />
          <span>Loading ingested documents...</span>
        </div>
      ) : error ? (
        <div
          role="alert"
          className="mt-4 rounded-lg border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-900"
        >
          <span className="font-semibold">Error: </span>
          {error}
        </div>
      ) : documents.length === 0 ? (
        <p className="py-8 text-center text-sm text-zinc-500">
          No documents ingested yet. Add plain text or upload a PDF to populate
          the knowledge base.
        </p>
      ) : (
        <ul className="mt-4 space-y-3">
          {documents.map((doc) => {
            const isDeleting = deletingId === doc.document_id;
            const preview =
              doc.extracted_text.length > 260
                ? `${doc.extracted_text.slice(0, 260)}...`
                : doc.extracted_text;

            return (
              <li
                key={doc.document_id}
                className="rounded-xl border border-zinc-200 bg-stone-50/70 p-4"
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="truncate text-sm font-semibold text-zinc-900">
                        {doc.title}
                      </h3>
                      <span className="rounded-md border border-zinc-300 bg-white px-2 py-0.5 text-xs font-medium text-zinc-700 uppercase">
                        {doc.file_type}
                      </span>
                      <span className="rounded-md border border-emerald-300 bg-emerald-50 px-2 py-0.5 text-xs font-medium text-emerald-900">
                        {doc.status}
                      </span>
                    </div>

                    <p className="text-xs text-zinc-600">
                      Source: <span className="text-zinc-800">{doc.source}</span>{" "}
                      &middot; Added:{" "}
                      <span className="text-zinc-800">
                        {formatTimestamp(doc.created_at)}
                      </span>{" "}
                      &middot; {doc.extracted_text.length.toLocaleString()} chars
                      {typeof doc.chunk_count === "number" && (
                        <>
                          {" "}
                          &middot; {doc.chunk_count} chunk
                          {doc.chunk_count === 1 ? "" : "s"}
                        </>
                      )}
                    </p>
                  </div>

                  <button
                    type="button"
                    onClick={() => onDelete(doc.document_id, doc.title)}
                    disabled={isDeleting}
                    className="inline-flex min-h-9 items-center gap-2 rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-700 transition hover:bg-rose-50 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {isDeleting ? "Deleting..." : "Delete"}
                  </button>
                </div>

                <details className="mt-3 border-t border-zinc-200 pt-2.5 text-sm">
                  <summary className="cursor-pointer text-xs font-medium text-zinc-600 hover:text-zinc-900">
                    Preview extracted text
                  </summary>
                  <p className="mt-2 whitespace-pre-wrap rounded-lg border border-zinc-200 bg-white p-3 text-xs leading-relaxed text-zinc-700">
                    {preview}
                  </p>
                </details>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
