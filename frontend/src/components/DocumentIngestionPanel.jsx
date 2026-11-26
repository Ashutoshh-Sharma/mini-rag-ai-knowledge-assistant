import { useId, useRef, useState } from "react";

const MAX_PDF_SIZE_BYTES = 10 * 1024 * 1024;
const ALLOWED_PDF_MIME_TYPES = new Set([
  "application/pdf",
  "application/x-pdf",
]);

export function DocumentIngestionPanel({
  isSubmitting,
  feedback,
  onSubmitText,
  onSubmitPdf,
  onClearFeedback,
}) {
  const headingId = useId();
  const titleId = useId();
  const titleHintId = useId();
  const titleErrorId = useId();
  const textId = useId();
  const textErrorId = useId();
  const fileId = useId();
  const fileHintId = useId();
  const fileErrorId = useId();

  const [mode, setMode] = useState("text");
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);
  const [fieldErrors, setFieldErrors] = useState({});

  const titleInputRef = useRef(null);
  const textInputRef = useRef(null);
  const fileInputRef = useRef(null);

  const validateTitle = (value, activeMode) => {
    const trimmed = value.trim();
    if (activeMode === "text" && !trimmed) {
      return "Enter a document title.";
    }
    if (trimmed.length > 255) {
      return "Document title must be 255 characters or fewer.";
    }
    return "";
  };

  const validateText = (value) => {
    if (!value.trim()) {
      return "Paste document text before ingesting.";
    }
    return "";
  };

  const validatePdfFile = (file) => {
    if (!file) {
      return "Select a PDF file to upload.";
    }
    const hasPdfExtension = file.name.toLowerCase().endsWith(".pdf");
    const hasPdfMime =
      !file.type || ALLOWED_PDF_MIME_TYPES.has(file.type.toLowerCase());
    if (!hasPdfExtension || !hasPdfMime) {
      return "Only PDF files (.pdf) are supported.";
    }
    if (file.size === 0) {
      return "Selected PDF file is empty.";
    }
    if (file.size > MAX_PDF_SIZE_BYTES) {
      return "PDF file must be 10 MB or smaller.";
    }
    return "";
  };

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    setFieldErrors({});
    onClearFeedback();
  };

  const handleTitleBlur = () => {
    const error = validateTitle(title, mode);
    setFieldErrors((prev) => ({ ...prev, title: error }));
  };

  const handleTextBlur = () => {
    const error = validateText(text);
    setFieldErrors((prev) => ({ ...prev, text: error }));
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0] || null;
    setSelectedFile(file);
    onClearFeedback();
    if (file) {
      const error = validatePdfFile(file);
      setFieldErrors((prev) => ({ ...prev, file: error }));
      if (!error && !title.trim()) {
        const inferred = file.name.replace(/\.pdf$/i, "").trim();
        if (inferred) {
          setTitle(inferred);
          setFieldErrors((prev) => ({ ...prev, title: "" }));
        }
      }
    } else {
      setFieldErrors((prev) => ({ ...prev, file: "" }));
    }
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    onClearFeedback();

    const nextErrors = {
      title: validateTitle(title, mode),
      text: mode === "text" ? validateText(text) : "",
      file: mode === "pdf" ? validatePdfFile(selectedFile) : "",
    };
    setFieldErrors(nextErrors);

    if (nextErrors.title) {
      titleInputRef.current?.focus();
      return;
    }
    if (mode === "text" && nextErrors.text) {
      textInputRef.current?.focus();
      return;
    }
    if (mode === "pdf" && nextErrors.file) {
      fileInputRef.current?.focus();
      return;
    }

    if (mode === "text") {
      const ok = await onSubmitText({ title: title.trim(), text: text.trim() });
      if (ok) {
        setTitle("");
        setText("");
        setFieldErrors({});
      }
      return;
    }

    const ok = await onSubmitPdf({
      file: selectedFile,
      title: title.trim(),
    });
    if (ok) {
      setTitle("");
      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      setFieldErrors({});
    }
  };

  const titleDescribedBy = [
    titleHintId,
    fieldErrors.title ? titleErrorId : null,
  ]
    .filter(Boolean)
    .join(" ");

  const fileDescribedBy = [
    fileHintId,
    fieldErrors.file ? fileErrorId : null,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <section
      aria-labelledby={headingId}
      className="rounded-xl border border-zinc-200 bg-white p-6 shadow-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-200 pb-4">
        <div>
          <h2 id={headingId} className="text-base font-semibold text-zinc-900">
            Ingest Knowledge Source
          </h2>
          <p className="mt-0.5 text-sm text-zinc-600">
            Clean, chunk, embed via Gemini, and index into Qdrant Cloud.
          </p>
        </div>

        <div
          role="group"
          aria-label="Ingestion input method"
          className="inline-flex rounded-lg border border-zinc-300 bg-stone-50 p-1"
        >
          <button
            type="button"
            onClick={() => handleModeChange("text")}
            aria-pressed={mode === "text"}
            className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
              mode === "text"
                ? "bg-zinc-900 text-white shadow-xs"
                : "text-zinc-600 hover:text-zinc-900"
            }`}
          >
            Paste Text
          </button>
          <button
            type="button"
            onClick={() => handleModeChange("pdf")}
            aria-pressed={mode === "pdf"}
            className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
              mode === "pdf"
                ? "bg-zinc-900 text-white shadow-xs"
                : "text-zinc-600 hover:text-zinc-900"
            }`}
          >
            Upload PDF
          </button>
        </div>
      </div>

      <form
        onSubmit={handleSubmit}
        noValidate
        aria-labelledby={headingId}
        className="mt-5 space-y-5"
      >
        <div className="flex flex-col gap-1.5">
          <label
            htmlFor={titleId}
            className="text-sm font-medium text-zinc-800"
          >
            Document Title{" "}
            {mode === "text" && (
              <span aria-hidden="true" className="text-rose-600">
                *
              </span>
            )}
          </label>
          <span id={titleHintId} className="text-xs text-zinc-500">
            {mode === "text"
              ? "Required. Give this text snippet a descriptive name."
              : "Optional for PDFs. Defaults to the PDF filename if left blank."}
          </span>
          <input
            ref={titleInputRef}
            id={titleId}
            name="title"
            type="text"
            value={title}
            maxLength={255}
            disabled={isSubmitting}
            required={mode === "text"}
            aria-invalid={fieldErrors.title ? "true" : "false"}
            aria-describedby={titleDescribedBy}
            onChange={(event) => {
              const next = event.target.value;
              setTitle(next);
              if (fieldErrors.title) {
                setFieldErrors((prev) => ({
                  ...prev,
                  title: validateTitle(next, mode),
                }));
              }
            }}
            onBlur={handleTitleBlur}
            placeholder={
              mode === "text"
                ? "e.g., RAG System Design Notes"
                : "e.g., Company Handbook (optional)"
            }
            className="min-h-11 rounded-lg border border-zinc-400 bg-white px-3.5 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-sky-600 disabled:bg-zinc-100 aria-[invalid=true]:border-rose-600"
          />
          {fieldErrors.title && (
            <p id={titleErrorId} className="text-xs font-medium text-rose-700">
              Error: {fieldErrors.title}
            </p>
          )}
        </div>

        {mode === "text" ? (
          <div className="flex flex-col gap-1.5">
            <label
              htmlFor={textId}
              className="text-sm font-medium text-zinc-800"
            >
              Document Text{" "}
              <span aria-hidden="true" className="text-rose-600">
                *
              </span>
            </label>
            <textarea
              ref={textInputRef}
              id={textId}
              name="text"
              rows={6}
              value={text}
              disabled={isSubmitting}
              required
              aria-invalid={fieldErrors.text ? "true" : "false"}
              aria-describedby={fieldErrors.text ? textErrorId : undefined}
              onChange={(event) => {
                const next = event.target.value;
                setText(next);
                if (fieldErrors.text) {
                  setFieldErrors((prev) => ({
                    ...prev,
                    text: validateText(next),
                  }));
                }
              }}
              onBlur={handleTextBlur}
              placeholder="Paste plain text knowledge content here..."
              className="min-h-36 w-full resize-y rounded-lg border border-zinc-400 bg-white px-3.5 py-2.5 text-sm text-zinc-900 placeholder:text-zinc-400 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-sky-600 disabled:bg-zinc-100 aria-[invalid=true]:border-rose-600"
            />
            {fieldErrors.text && (
              <p id={textErrorId} className="text-xs font-medium text-rose-700">
                Error: {fieldErrors.text}
              </p>
            )}
          </div>
        ) : (
          <div className="flex flex-col gap-1.5">
            <label
              htmlFor={fileId}
              className="text-sm font-medium text-zinc-800"
            >
              PDF File{" "}
              <span aria-hidden="true" className="text-rose-600">
                *
              </span>
            </label>
            <span id={fileHintId} className="text-xs text-zinc-500">
              Accepted format: .pdf (application/pdf), up to 10 MB.
            </span>
            <input
              ref={fileInputRef}
              id={fileId}
              name="file"
              type="file"
              accept=".pdf,application/pdf"
              disabled={isSubmitting}
              required
              aria-invalid={fieldErrors.file ? "true" : "false"}
              aria-describedby={fileDescribedBy}
              onChange={handleFileChange}
              className="block w-full cursor-pointer rounded-lg border border-dashed border-zinc-400 bg-stone-50 px-3.5 py-3 text-sm text-zinc-700 file:mr-4 file:cursor-pointer file:rounded-md file:border file:border-zinc-300 file:bg-white file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-zinc-800 hover:file:bg-zinc-50 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-sky-600 disabled:cursor-not-allowed disabled:opacity-60 aria-[invalid=true]:border-rose-600"
            />
            {selectedFile && !fieldErrors.file && (
              <p className="text-xs text-zinc-600">
                Selected: {selectedFile.name} (
                {(selectedFile.size / 1024).toFixed(1)} KB)
              </p>
            )}
            {fieldErrors.file && (
              <p id={fileErrorId} className="text-xs font-medium text-rose-700">
                Error: {fieldErrors.file}
              </p>
            )}
          </div>
        )}

        <div aria-live="polite" className="min-h-6">
          {feedback && (
            <div
              role="status"
              className={`rounded-lg border px-4 py-3 text-sm ${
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
        </div>

        <div className="flex items-center justify-end">
          <button
            type="submit"
            disabled={isSubmitting}
            className="inline-flex min-h-11 items-center gap-2 rounded-lg bg-zinc-900 px-5 py-2.5 text-sm font-medium text-white shadow-xs transition hover:bg-zinc-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isSubmitting && (
              <progress
                aria-label="Ingesting document"
                className="loading-spinner"
              />
            )}
            {isSubmitting
              ? mode === "text"
                ? "Ingesting text..."
                : "Uploading PDF..."
              : mode === "text"
                ? "Ingest Text"
                : "Upload & Index PDF"}
          </button>
        </div>
      </form>
    </section>
  );
}
