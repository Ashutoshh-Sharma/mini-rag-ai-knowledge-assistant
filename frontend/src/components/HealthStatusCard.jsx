import { API_BASE_URL } from "../services/api";

export function HealthStatusCard({ status, data, error, onRefresh }) {
  const isLoading = status === "loading";
  const isHealthy = status === "healthy";

  return (
    <section
      aria-labelledby="backend-status-heading"
      aria-live="polite"
      className="rounded-xl border border-zinc-200 bg-white p-6 shadow-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          {isLoading ? (
            <progress
              aria-label="Checking backend health"
              className="loading-spinner"
            />
          ) : (
            <span
              aria-hidden="true"
              className={`inline-block h-3 w-3 rounded-full ${
                isHealthy ? "bg-emerald-600" : "bg-rose-600"
              }`}
            />
          )}
          <div>
            <h2
              id="backend-status-heading"
              className="text-base font-semibold text-zinc-900"
            >
              Backend API Status
            </h2>
            <p className="text-sm text-zinc-600">
              {isLoading && "Checking /api/health..."}
              {isHealthy && "Connected (status: ok)"}
              {status === "error" && `Disconnected: ${error}`}
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={isLoading}
          className="min-h-10 rounded-lg border border-zinc-300 bg-white px-3.5 py-2 text-sm font-medium text-zinc-800 shadow-xs transition hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isLoading ? "Checking..." : "Refresh"}
        </button>
      </div>

      <dl className="mt-5 grid grid-cols-1 gap-3 border-t border-zinc-200 pt-4 text-sm sm:grid-cols-4">
        <div>
          <dt className="text-xs text-zinc-500">API Base URL</dt>
          <dd className="mt-0.5 truncate font-mono text-xs text-zinc-900">
            {API_BASE_URL}
          </dd>
        </div>
        {isHealthy && data && (
          <>
            <div>
              <dt className="text-xs text-zinc-500">Service</dt>
              <dd className="mt-0.5 font-medium text-zinc-900">
                {data.app_name}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-zinc-500">Environment</dt>
              <dd className="mt-0.5 font-medium text-zinc-900">
                {data.environment}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-zinc-500">Version</dt>
              <dd className="mt-0.5 font-medium text-zinc-900">
                {data.version}
              </dd>
            </div>
          </>
        )}
      </dl>
    </section>
  );
}
