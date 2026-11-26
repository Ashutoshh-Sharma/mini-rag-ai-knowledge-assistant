import { useId, useRef, useState } from "react";

export function ChatWorkspace({
  messages,
  isQuerying,
  selectedMessageId,
  documentCount,
  onSelectMessage,
  onSendQuestion,
  onGoToKnowledgeBase,
}) {
  const inputId = useId();
  const errorId = useId();
  const topKId = useId();

  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(10);
  const [inputError, setInputError] = useState("");

  const formRef = useRef(null);
  const textareaRef = useRef(null);

  const handleSubmit = async (event) => {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      setInputError("Enter a question before sending.");
      textareaRef.current?.focus();
      return;
    }

    setInputError("");
    setQuestion("");
    await onSendQuestion({ question: trimmed, topK });
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      if (!isQuerying) {
        formRef.current?.requestSubmit();
      }
    }
  };

  return (
    <section
      aria-label="Assistant chat"
      className="flex min-h-[34rem] flex-col rounded-xl border border-zinc-200 bg-white shadow-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 px-5 py-3.5">
        <div>
          <h2 className="text-sm font-semibold text-zinc-900">
            Grounded Q&amp;A Assistant
          </h2>
          <p className="text-xs text-zinc-500">
            Answers are generated strictly from retrieved and reranked chunks.
          </p>
        </div>
        <span className="rounded-full border border-zinc-200 bg-stone-50 px-2.5 py-1 text-xs font-medium text-zinc-700">
          {documentCount} source{documentCount === 1 ? "" : "s"} indexed
        </span>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto px-5 py-5">
        {messages.length === 0 ? (
          <div className="mx-auto my-8 max-w-lg rounded-xl border border-zinc-200 bg-stone-50 p-6 text-center">
            <h3 className="text-base font-semibold text-zinc-900">
              Ask your knowledge base
            </h3>
            <p className="mt-1.5 text-sm leading-relaxed text-zinc-600">
              {documentCount > 0
                ? "Enter a question below to run vector retrieval, MMR diversification, Cohere reranking, and grounded answer generation."
                : "Your knowledge base is empty. Add text or upload a PDF first, or test how the assistant handles missing context."}
            </p>
            {documentCount === 0 && (
              <button
                type="button"
                onClick={onGoToKnowledgeBase}
                className="mt-4 rounded-lg border border-zinc-300 bg-white px-4 py-2 text-sm font-medium text-zinc-800 shadow-xs transition hover:bg-zinc-50"
              >
                Add documents to Knowledge Base
              </button>
            )}
          </div>
        ) : (
          <div className="space-y-4">
            {messages.map((msg) => {
              if (msg.role === "user") {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-zinc-900 px-4 py-3 text-sm leading-relaxed text-zinc-50 shadow-xs">
                      <p className="whitespace-pre-wrap">{msg.content}</p>
                    </div>
                  </div>
                );
              }

              const isSelected = msg.id === selectedMessageId;
              const resp = msg.response;

              if (msg.error) {
                return (
                  <div
                    key={msg.id}
                    role="alert"
                    className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-900"
                  >
                    <p className="font-semibold">Request Error</p>
                    <p className="mt-1">{msg.error}</p>
                  </div>
                );
              }

              return (
                <article
                  key={msg.id}
                  className={`rounded-xl border p-4 transition ${
                    isSelected
                      ? "border-sky-500 bg-white ring-1 ring-sky-500/20"
                      : "border-zinc-200 bg-stone-50/70"
                  }`}
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold tracking-wide text-zinc-700 uppercase">
                        Assistant
                      </span>
                      {resp && !resp.answered && (
                        <span className="rounded-md border border-amber-300 bg-amber-50 px-2 py-0.5 text-xs font-medium text-amber-900">
                          No relevant answer found
                        </span>
                      )}
                      {resp?.model && (
                        <span className="rounded-md border border-zinc-200 bg-white px-2 py-0.5 text-xs text-zinc-600">
                          {resp.model}
                        </span>
                      )}
                    </div>

                    <button
                      type="button"
                      onClick={() => onSelectMessage(msg.id)}
                      aria-pressed={isSelected}
                      className="rounded-md border border-zinc-300 bg-white px-2.5 py-1 text-xs font-medium text-zinc-700 transition hover:bg-zinc-50"
                    >
                      {isSelected ? "Inspecting" : "Inspect sources"}
                    </button>
                  </div>

                  <p className="whitespace-pre-wrap text-sm leading-relaxed text-zinc-900">
                    {msg.content}
                  </p>

                  {resp?.citations?.length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-1.5 border-t border-zinc-200 pt-3">
                      {resp.citations.map((citation) => (
                        <button
                          key={`${msg.id}-${citation.chunk_id}`}
                          type="button"
                          onClick={() => onSelectMessage(msg.id)}
                          className="rounded-md border border-zinc-200 bg-white px-2 py-1 text-xs text-zinc-700 transition hover:border-sky-400 hover:text-sky-800"
                        >
                          [{citation.source_number}] {citation.document_title}{" "}
                          <span className="text-zinc-400">&middot;</span>{" "}
                          {citation.section}
                        </button>
                      ))}
                    </div>
                  )}

                  {resp?.retrieval_info && (
                    <p className="mt-2.5 text-xs text-zinc-500">
                      Measured: {resp.retrieval_info.total_retrieved} retrieved
                      &middot; {resp.retrieval_info.total_reranked} reranked
                      &middot; {resp.duration_ms} ms total
                    </p>
                  )}
                </article>
              );
            })}
          </div>
        )}

        {isQuerying && (
          <div
            aria-live="polite"
            className="flex items-center gap-3 rounded-xl border border-zinc-200 bg-stone-50 px-4 py-3 text-sm text-zinc-700"
          >
            <progress
              aria-label="Searching and generating grounded answer"
              className="loading-spinner"
            />
            <span>
              Embedding question, retrieving context, reranking, and generating
              grounded answer...
            </span>
          </div>
        )}
      </div>

      <form
        ref={formRef}
        onSubmit={handleSubmit}
        noValidate
        className="border-t border-zinc-200 bg-stone-50/60 p-4"
      >
        <div className="space-y-2.5">
          <div className="flex items-center justify-between gap-3">
            <label
              htmlFor={inputId}
              className="text-xs font-medium text-zinc-700"
            >
              Ask a question (Enter to send, Shift+Enter for new line)
            </label>
            <div className="flex items-center gap-2">
              <label htmlFor={topKId} className="text-xs text-zinc-600">
                Top-K:
              </label>
              <select
                id={topKId}
                value={topK}
                disabled={isQuerying}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rounded-md border border-zinc-300 bg-white px-2 py-1 text-xs font-medium text-zinc-800 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-sky-600"
              >
                <option value={5}>5</option>
                <option value={10}>10</option>
                <option value={15}>15</option>
              </select>
            </div>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
            <div className="flex-1">
              <textarea
                ref={textareaRef}
                id={inputId}
                name="question"
                rows={2}
                value={question}
                disabled={isQuerying}
                aria-invalid={inputError ? "true" : "false"}
                aria-describedby={inputError ? errorId : undefined}
                onChange={(event) => {
                  const next = event.target.value;
                  setQuestion(next);
                  if (inputError && next.trim()) {
                    setInputError("");
                  }
                }}
                onKeyDown={handleKeyDown}
                placeholder="Ask a question about your uploaded documents..."
                className="min-h-12 w-full resize-y rounded-lg border border-zinc-300 bg-white px-3.5 py-2.5 text-sm text-zinc-900 placeholder:text-zinc-400 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-sky-600 disabled:bg-zinc-100 aria-[invalid=true]:border-rose-600"
              />
            </div>

            <button
              type="submit"
              disabled={isQuerying}
              className="inline-flex min-h-11 shrink-0 items-center justify-center gap-2 rounded-lg bg-zinc-900 px-5 py-2.5 text-sm font-medium text-white shadow-xs transition hover:bg-zinc-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isQuerying && (
                <progress
                  aria-label="Sending question"
                  className="loading-spinner"
                />
              )}
              <span>{isQuerying ? "Thinking..." : "Send"}</span>
            </button>
          </div>

          {inputError && (
            <p id={errorId} className="text-xs font-medium text-rose-700">
              Error: {inputError}
            </p>
          )}
        </div>
      </form>
    </section>
  );
}

