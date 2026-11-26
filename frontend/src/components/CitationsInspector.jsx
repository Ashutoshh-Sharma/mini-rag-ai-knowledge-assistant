export function CitationsInspector({ selectedMessage }) {
  const response = selectedMessage?.response || null;
  const error = selectedMessage?.error || null;

  return (
    <aside
      aria-label="Citations and retrieval transparency"
      className="space-y-4"
    >
      <section className="rounded-xl border border-zinc-200 bg-white p-5 shadow-xs">
        <h2 className="text-sm font-semibold text-zinc-900">
          Citations &amp; Sources
        </h2>
        <p className="mt-0.5 text-xs text-zinc-500">
          Verified directly from retrieved chunk metadata.
        </p>

        {!selectedMessage ? (
          <p className="mt-4 rounded-lg border border-zinc-200 bg-stone-50 px-3.5 py-4 text-xs text-zinc-600">
            Ask a question to inspect cited chunks, relevance scores, and
            retrieval metrics.
          </p>
        ) : error ? (
          <p className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-3 text-xs text-rose-800">
            No citations available because the selected request failed.
          </p>
        ) : response?.citations?.length === 0 ? (
          <p className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-3 text-xs text-amber-900">
            No citations returned because the retrieved context did not contain
            sufficient supporting evidence.
          </p>
        ) : (
          <ul className="mt-4 space-y-3">
            {response.citations.map((citation) => (
              <li
                key={citation.chunk_id}
                className="rounded-lg border border-zinc-200 bg-stone-50/70 p-3.5"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0">
                    <p className="text-xs font-semibold text-zinc-900">
                      [Source {citation.source_number}] {citation.document_title}
                    </p>
                    <p className="mt-0.5 text-xs text-zinc-600">
                      {citation.source} &middot; Section: {citation.section}
                    </p>
                  </div>
                  <span className="shrink-0 rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 text-xs font-medium text-sky-900">
                    Score: {citation.relevance_score.toFixed(3)}
                  </span>
                </div>

                <p className="mt-2 rounded-md border border-zinc-200 bg-white p-2.5 text-xs leading-relaxed text-zinc-700">
                  {citation.relevant_snippet}
                </p>

                <p className="mt-2 truncate font-mono text-[11px] text-zinc-500">
                  Chunk: {citation.chunk_id}
                </p>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="rounded-xl border border-zinc-200 bg-white p-5 shadow-xs">
        <h2 className="text-sm font-semibold text-zinc-900">
          Retrieval Transparency
        </h2>

        {!response ? (
          <p className="mt-3 text-xs text-zinc-500">
            Timing, chunk counts, token usage, and estimated cost appear here
            after a query runs.
          </p>
        ) : (
          <div className="mt-4 space-y-4">
            <div>
              <p className="text-[11px] font-semibold tracking-wide text-zinc-500 uppercase">
                Measured Metrics
              </p>
              <dl className="mt-2 grid grid-cols-2 gap-2.5 text-xs">
                <div className="rounded-lg border border-zinc-200 bg-stone-50 p-2.5">
                  <dt className="text-zinc-500">Retrieved chunks</dt>
                  <dd className="mt-0.5 font-semibold text-zinc-900">
                    {response.retrieval_info.total_retrieved} /{" "}
                    {response.retrieval_info.top_k}
                  </dd>
                </div>
                <div className="rounded-lg border border-zinc-200 bg-stone-50 p-2.5">
                  <dt className="text-zinc-500">Reranked chunks</dt>
                  <dd className="mt-0.5 font-semibold text-zinc-900">
                    {response.retrieval_info.total_reranked} /{" "}
                    {response.retrieval_info.final_k}
                  </dd>
                </div>
                <div className="rounded-lg border border-zinc-200 bg-stone-50 p-2.5">
                  <dt className="text-zinc-500">Retrieval duration</dt>
                  <dd className="mt-0.5 font-semibold text-zinc-900">
                    {response.retrieval_info.retrieval_duration_ms} ms
                  </dd>
                </div>
                <div className="rounded-lg border border-zinc-200 bg-stone-50 p-2.5">
                  <dt className="text-zinc-500">Total duration</dt>
                  <dd className="mt-0.5 font-semibold text-zinc-900">
                    {response.duration_ms} ms
                  </dd>
                </div>
                <div className="rounded-lg border border-zinc-200 bg-stone-50 p-2.5">
                  <dt className="text-zinc-500">MMR lambda</dt>
                  <dd className="mt-0.5 font-semibold text-zinc-900">
                    {response.retrieval_info.mmr_lambda}
                  </dd>
                </div>
                <div className="rounded-lg border border-zinc-200 bg-stone-50 p-2.5">
                  <dt className="text-zinc-500">LLM tokens (provider)</dt>
                  <dd className="mt-0.5 font-semibold text-zinc-900">
                    {response.token_usage
                      ? `${response.token_usage.total_tokens} (${response.token_usage.prompt_tokens} in / ${response.token_usage.completion_tokens} out)`
                      : "Not invoked"}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="border-t border-zinc-200 pt-3">
              <p className="text-[11px] font-semibold tracking-wide text-zinc-500 uppercase">
                Estimated Cost
              </p>
              {response.cost_estimate ? (
                <div className="mt-2 rounded-lg border border-zinc-200 bg-stone-50 p-3 text-xs">
                  <p className="font-semibold text-zinc-900">
                    ~${response.cost_estimate.estimated_cost_usd.toFixed(6)} USD{" "}
                    <span className="font-normal text-zinc-600">(Estimate)</span>
                  </p>
                  <p className="mt-1 text-zinc-600">
                    {response.cost_estimate.disclaimer}
                  </p>
                </div>
              ) : (
                <p className="mt-1.5 text-xs text-zinc-500">
                  Cost estimate unavailable (no LLM call or no published pricing
                  for the active model).
                </p>
              )}
            </div>

            {response.source_snippets?.length > 0 && (
              <details className="border-t border-zinc-200 pt-3 text-xs">
                <summary className="cursor-pointer font-medium text-zinc-700 hover:text-zinc-950">
                  Inspect all {response.source_snippets.length} reranked
                  snippets
                </summary>
                <ul className="mt-2.5 space-y-2">
                  {response.source_snippets.map((item) => (
                    <li
                      key={item.chunk_id}
                      className="rounded-lg border border-zinc-200 bg-stone-50 p-2.5"
                    >
                      <p className="font-medium text-zinc-900">
                        [{item.source_number}] {item.document_title} &middot;{" "}
                        {item.section}
                      </p>
                      <p className="mt-0.5 text-[11px] text-zinc-500">
                        Vector: {item.similarity_score.toFixed(3)}
                        {typeof item.mmr_score === "number" &&
                          ` · MMR: ${item.mmr_score.toFixed(3)}`}
                        {` · Rerank: ${item.relevance_score.toFixed(3)}`}
                      </p>
                      <p className="mt-1.5 text-zinc-700">{item.snippet}</p>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        )}
      </section>
    </aside>
  );
}

