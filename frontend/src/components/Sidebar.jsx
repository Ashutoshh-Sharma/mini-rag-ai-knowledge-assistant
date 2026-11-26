import { useEffect } from "react";

const NAV_ITEMS = [
  { id: "chat", label: "Assistant Chat" },
  { id: "knowledge-base", label: "Knowledge Base" },
  { id: "documents", label: "Documents" },
  { id: "status", label: "System Status" },
];

export function Sidebar({
  activeTab,
  onSelectTab,
  onNewConversation,
  documentCount,
  healthStatus,
  isMobileOpen,
  onCloseMobile,
}) {
  useEffect(() => {
    if (!isMobileOpen) return undefined;
    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        onCloseMobile();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isMobileOpen, onCloseMobile]);

  const handleNavClick = (tabId) => {
    onSelectTab(tabId);
    onCloseMobile();
  };

  const handleNewChat = () => {
    onNewConversation();
    onSelectTab("chat");
    onCloseMobile();
  };

  const statusLabel =
    healthStatus === "healthy"
      ? "API Online"
      : healthStatus === "loading"
        ? "Checking API..."
        : "API Offline";

  const statusDotClass =
    healthStatus === "healthy"
      ? "bg-emerald-600"
      : healthStatus === "loading"
        ? "bg-amber-500"
        : "bg-rose-600";

  const navContent = (
    <div className="flex h-full flex-col justify-between bg-white px-4 py-5">
      <div className="space-y-6">
        <div className="flex items-center justify-between px-1">
          <div className="flex items-center gap-2.5">
            <div
              aria-hidden="true"
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-zinc-200 bg-zinc-900 text-xs font-semibold tracking-tight text-white shadow-xs"
            >
              MR
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight text-zinc-900">
                Mini RAG
              </p>
              <p className="text-xs text-zinc-500">Knowledge Assistant</p>
            </div>
          </div>

          {isMobileOpen && (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close navigation menu"
              className="rounded-md border border-zinc-300 px-2 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-100 lg:hidden"
            >
              Close
            </button>
          )}
        </div>

        <button
          type="button"
          onClick={handleNewChat}
          className="flex w-full items-center justify-center gap-2 rounded-lg border border-zinc-300 bg-zinc-900 px-3.5 py-2.5 text-sm font-medium text-white shadow-xs transition hover:bg-zinc-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
        >
          <span aria-hidden="true">+</span>
          <span>New conversation</span>
        </button>

        <nav aria-label="Primary navigation">
          <ul className="space-y-1">
            {NAV_ITEMS.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => handleNavClick(item.id)}
                    aria-current={isActive ? "page" : undefined}
                    className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm font-medium transition focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                      isActive
                        ? "bg-zinc-100 text-zinc-950"
                        : "text-zinc-600 hover:bg-zinc-50 hover:text-zinc-900"
                    }`}
                  >
                    <span>{item.label}</span>
                    {item.id === "documents" && (
                      <span className="rounded-full border border-zinc-200 bg-white px-2 py-0.5 text-xs font-medium text-zinc-700">
                        {documentCount}
                      </span>
                    )}
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>
      </div>

      <div className="border-t border-zinc-200 pt-4">
        <button
          type="button"
          onClick={() => handleNavClick("status")}
          className="flex w-full items-center justify-between rounded-lg border border-zinc-200 bg-stone-50 px-3 py-2 text-left text-xs transition hover:bg-zinc-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
        >
          <span className="flex items-center gap-2 font-medium text-zinc-700">
            <span
              aria-hidden="true"
              className={`inline-block h-2 w-2 rounded-full ${statusDotClass}`}
            />
            {statusLabel}
          </span>
          <span className="text-zinc-500">View</span>
        </button>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden w-64 shrink-0 border-r border-zinc-200 bg-white lg:block">
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {isMobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            aria-hidden="true"
            onClick={onCloseMobile}
            className="fixed inset-0 bg-zinc-900/30 backdrop-blur-[1px]"
          />
          <aside
            aria-label="Mobile navigation"
            className="relative z-50 w-72 max-w-[85vw] border-r border-zinc-200 bg-white shadow-xl"
          >
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}

