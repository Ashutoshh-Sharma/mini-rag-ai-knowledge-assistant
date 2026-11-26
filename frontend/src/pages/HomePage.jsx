import { useState } from "react";
import { ChatWorkspace } from "../components/ChatWorkspace";
import { CitationsInspector } from "../components/CitationsInspector";
import { DocumentIngestionPanel } from "../components/DocumentIngestionPanel";
import { DocumentList } from "../components/DocumentList";
import { HealthStatusCard } from "../components/HealthStatusCard";
import { Sidebar } from "../components/Sidebar";
import { useChat } from "../hooks/useChat";
import { useDocuments } from "../hooks/useDocuments";
import { useHealthCheck } from "../hooks/useHealthCheck";
import { useSystemStatus } from "../hooks/useSystemStatus";

const VIEW_HEADERS = {
  chat: {
    title: "Assistant Chat",
    subtitle:
      "Query your indexed documents with MMR diversification, Cohere reranking, and Groq grounded answers.",
  },
  "knowledge-base": {
    title: "Knowledge Base",
    subtitle:
      "Add plain text or PDF documents to the retrieval pipeline and manage existing sources.",
  },
  documents: {
    title: "Documents",
    subtitle:
      "Inspect ingested sources, chunk counts, extracted text previews, and delete documents.",
  },
  status: {
    title: "System Status",
    subtitle:
      "Monitor backend API connectivity and active RAG pipeline configuration.",
  },
};

export function HomePage() {
  const [activeTab, setActiveTab] = useState("chat");
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false);

  const { data: healthData, status: healthStatus, error: healthError, refresh: refreshHealth } =
    useHealthCheck();
  const {
    data: systemData,
    status: systemStatus,
    error: systemError,
    refresh: refreshSystem,
  } = useSystemStatus();
  const {
    documents,
    isLoadingList,
    listError,
    isSubmitting,
    deletingId,
    feedback,
    refreshDocuments,
    submitText,
    submitPdf,
    removeDocument,
    clearFeedback,
  } = useDocuments();
  const {
    messages,
    isQuerying,
    selectedMessageId,
    selectedAssistantMessage,
    setSelectedMessageId,
    sendQuestion,
    startNewConversation,
  } = useChat();

  const handleSelectTab = (tabId) => {
    setActiveTab(tabId);
    clearFeedback();
  };

  const headerInfo = VIEW_HEADERS[activeTab] || VIEW_HEADERS.chat;

  return (
    <div className="flex min-h-screen bg-stone-50 text-zinc-900">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        onNewConversation={startNewConversation}
        documentCount={documents.length}
        healthStatus={healthStatus}
        isMobileOpen={isMobileMenuOpen}
        onCloseMobile={() => setIsMobileMenuOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 border-b border-zinc-200 bg-white/95 backdrop-blur-xs">
          <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setIsMobileMenuOpen(true)}
                aria-label="Open navigation menu"
                className="rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50 lg:hidden"
              >
                Menu
              </button>
              <div>
                <h1 className="text-base font-semibold tracking-tight text-zinc-900 sm:text-lg">
                  {headerInfo.title}
                </h1>
                <p className="hidden text-xs text-zinc-500 sm:block">
                  {headerInfo.subtitle}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleSelectTab("knowledge-base")}
                className="rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 transition hover:bg-zinc-50"
              >
                + Add Source
              </button>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
          {activeTab === "chat" && (
            <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
              <div className="xl:col-span-7">
                <ChatWorkspace
                  messages={messages}
                  isQuerying={isQuerying}
                  selectedMessageId={selectedMessageId}
                  documentCount={documents.length}
                  onSelectMessage={setSelectedMessageId}
                  onSendQuestion={sendQuestion}
                  onGoToKnowledgeBase={() => handleSelectTab("knowledge-base")}
                />
              </div>
              <div className="xl:col-span-5">
                <CitationsInspector
                  selectedMessage={selectedAssistantMessage}
                />
              </div>
            </div>
          )}

          {activeTab === "knowledge-base" && (
            <div className="mx-auto max-w-4xl space-y-6">
              <DocumentIngestionPanel
                isSubmitting={isSubmitting}
                feedback={feedback}
                onSubmitText={submitText}
                onSubmitPdf={submitPdf}
                onClearFeedback={clearFeedback}
              />
              <DocumentList
                documents={documents}
                isLoading={isLoadingList}
                error={listError}
                deletingId={deletingId}
                onRefresh={refreshDocuments}
                onDelete={removeDocument}
              />
            </div>
          )}

          {activeTab === "documents" && (
            <div className="mx-auto max-w-4xl">
              <DocumentList
                documents={documents}
                isLoading={isLoadingList}
                error={listError}
                feedback={feedback}
                deletingId={deletingId}
                onRefresh={refreshDocuments}
                onDelete={removeDocument}
              />
            </div>
          )}

          {activeTab === "status" && (
            <div className="mx-auto max-w-4xl space-y-6">
              <HealthStatusCard
                status={healthStatus}
                data={healthData}
                error={healthError}
                onRefresh={() => {
                  refreshHealth();
                  refreshSystem();
                }}
              />

              <section
                aria-labelledby="pipeline-config-heading"
                aria-live="polite"
                className="rounded-xl border border-zinc-200 bg-white p-6 shadow-xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2
                      id="pipeline-config-heading"
                      className="text-base font-semibold text-zinc-900"
                    >
                      RAG Pipeline Configuration
                    </h2>
                    <p className="mt-0.5 text-sm text-zinc-600">
                      Live non-secret runtime settings reported by{" "}
                      <code>/api/system/status</code>.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={refreshSystem}
                    disabled={systemStatus === "loading"}
                    className="min-h-9 rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 shadow-xs transition hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {systemStatus === "loading" ? "Loading..." : "Reload Config"}
                  </button>
                </div>

                {systemStatus === "loading" ? (
                  <div className="mt-4 flex items-center gap-3 border-t border-zinc-200 pt-4 text-sm text-zinc-600">
                    <progress
                      aria-label="Loading pipeline configuration"
                      className="loading-spinner"
                    />
                    <span>Loading active pipeline configuration...</span>
                  </div>
                ) : systemStatus === "error" || !systemData ? (
                  <div
                    role="alert"
                    className="mt-4 rounded-lg border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-900"
                  >
                    <span className="font-semibold">Offline / Error: </span>
                    {systemError ||
                      "Unable to fetch runtime pipeline configuration from backend."}
                  </div>
                ) : (
                  <dl className="mt-4 grid grid-cols-1 gap-3 border-t border-zinc-200 pt-4 text-sm sm:grid-cols-2">
                    <div className="rounded-lg border border-zinc-200 bg-stone-50 p-3.5">
                      <dt className="text-xs text-zinc-500">Chunking</dt>
                      <dd className="mt-1 font-medium text-zinc-900">
                        <code>{systemData.chunking.tokenizer_encoding}</code>{" "}
                        &middot; {systemData.chunking.chunk_size_tokens} tokens,{" "}
                        {systemData.chunking.chunk_overlap_tokens} overlap
                      </dd>
                    </div>

                    <div className="rounded-lg border border-zinc-200 bg-stone-50 p-3.5">
                      <div className="flex items-center justify-between gap-2">
                        <dt className="text-xs text-zinc-500">Embeddings</dt>
                        <span
                          className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${
                            systemData.embedding.configured
                              ? "border-emerald-300 bg-emerald-50 text-emerald-900"
                              : "border-rose-300 bg-rose-50 text-rose-900"
                          }`}
                        >
                          {systemData.embedding.configured
                            ? "Configured"
                            : "Missing Key"}
                        </span>
                      </div>
                      <dd className="mt-1 font-medium text-zinc-900">
                        <code>{systemData.embedding.model}</code> (
                        {systemData.embedding.dimensions}d, batch{" "}
                        {systemData.embedding.batch_size})
                      </dd>
                    </div>

                    <div className="rounded-lg border border-zinc-200 bg-stone-50 p-3.5">
                      <div className="flex items-center justify-between gap-2">
                        <dt className="text-xs text-zinc-500">Vector Store</dt>
                        <span
                          className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${
                            systemData.vector_store.configured
                              ? "border-emerald-300 bg-emerald-50 text-emerald-900"
                              : "border-rose-300 bg-rose-50 text-rose-900"
                          }`}
                        >
                          {systemData.vector_store.configured
                            ? "Configured"
                            : "Missing Credentials"}
                        </span>
                      </div>
                      <dd className="mt-1 font-medium text-zinc-900">
                        Qdrant Cloud &middot;{" "}
                        <code>{systemData.vector_store.collection_name}</code> (
                        {systemData.vector_store.distance})
                      </dd>
                    </div>

                    <div className="rounded-lg border border-zinc-200 bg-stone-50 p-3.5">
                      <div className="flex items-center justify-between gap-2">
                        <dt className="text-xs text-zinc-500">
                          Retrieval &amp; Reranker
                        </dt>
                        <span
                          className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${
                            systemData.retrieval.cohere_configured
                              ? "border-emerald-300 bg-emerald-50 text-emerald-900"
                              : "border-rose-300 bg-rose-50 text-rose-900"
                          }`}
                        >
                          {systemData.retrieval.cohere_configured
                            ? "Configured"
                            : "Missing Key"}
                        </span>
                      </div>
                      <dd className="mt-1 font-medium text-zinc-900">
                        Top-{systemData.retrieval.top_k} &rarr; MMR (
                        &lambda;={systemData.retrieval.mmr_lambda}) &rarr;{" "}
                        <code>{systemData.retrieval.rerank_model}</code> (Top-
                        {systemData.retrieval.final_k})
                      </dd>
                    </div>

                    <div className="rounded-lg border border-zinc-200 bg-stone-50 p-3.5 sm:col-span-2">
                      <div className="flex items-center justify-between gap-2">
                        <dt className="text-xs text-zinc-500">
                          Answer Generation (LLM)
                        </dt>
                        <span
                          className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${
                            systemData.llm.configured
                              ? "border-emerald-300 bg-emerald-50 text-emerald-900"
                              : "border-rose-300 bg-rose-50 text-rose-900"
                          }`}
                        >
                          {systemData.llm.configured
                            ? "Configured"
                            : "Missing Key"}
                        </span>
                      </div>
                      <dd className="mt-1 font-medium text-zinc-900">
                        <code>{systemData.llm.model}</code> &middot; max{" "}
                        {systemData.llm.max_completion_tokens} completion tokens,
                        temperature {systemData.llm.temperature}, min relevance{" "}
                        {systemData.llm.min_relevance_score}
                      </dd>
                    </div>
                  </dl>
                )}
              </section>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
