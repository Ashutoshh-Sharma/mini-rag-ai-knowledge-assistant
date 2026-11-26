import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteDocument,
  fetchDocuments,
  ingestTextDocument,
  uploadPdfDocument,
} from "../services/api";

export function useDocuments() {
  const [documents, setDocuments] = useState([]);
  const [isLoadingList, setIsLoadingList] = useState(true);
  const [listError, setListError] = useState(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [feedback, setFeedback] = useState(null);
  const controllerRef = useRef(null);

  const loadDocuments = useCallback(async () => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;

    setIsLoadingList(true);
    setListError(null);

    try {
      const payload = await fetchDocuments(controller.signal);
      setDocuments(Array.isArray(payload?.documents) ? payload.documents : []);
    } catch (err) {
      if (err.name === "AbortError") {
        return;
      }
      setListError(err.message || "Unable to fetch documents.");
    } finally {
      setIsLoadingList(false);
    }
  }, []);

  useEffect(() => {
    loadDocuments();
    return () => controllerRef.current?.abort();
  }, [loadDocuments]);

  const submitText = useCallback(async ({ title, text }) => {
    setIsSubmitting(true);
    setFeedback(null);
    try {
      const created = await ingestTextDocument({ title, text });
      setDocuments((prev) => [created, ...prev]);
      setFeedback({
        type: "success",
        message: `Document "${created.title}" ingested successfully.`,
      });
      return true;
    } catch (err) {
      setFeedback({
        type: "error",
        message: err.message || "Unable to ingest pasted text.",
      });
      return false;
    } finally {
      setIsSubmitting(false);
    }
  }, []);

  const submitPdf = useCallback(async ({ file, title }) => {
    setIsSubmitting(true);
    setFeedback(null);
    try {
      const created = await uploadPdfDocument({ file, title });
      setDocuments((prev) => [created, ...prev]);
      setFeedback({
        type: "success",
        message: `PDF "${created.title}" uploaded and extracted successfully.`,
      });
      return true;
    } catch (err) {
      setFeedback({
        type: "error",
        message: err.message || "Unable to upload PDF document.",
      });
      return false;
    } finally {
      setIsSubmitting(false);
    }
  }, []);

  const removeDocument = useCallback(async (documentId, title) => {
    setDeletingId(documentId);
    setFeedback(null);
    try {
      await deleteDocument(documentId);
      setDocuments((prev) =>
        prev.filter((doc) => doc.document_id !== documentId)
      );
      setFeedback({
        type: "success",
        message: `Document "${title}" deleted.`,
      });
      return true;
    } catch (err) {
      setFeedback({
        type: "error",
        message: err.message || "Unable to delete document.",
      });
      return false;
    } finally {
      setDeletingId(null);
    }
  }, []);

  const clearFeedback = useCallback(() => {
    setFeedback(null);
  }, []);

  return {
    documents,
    isLoadingList,
    listError,
    isSubmitting,
    deletingId,
    feedback,
    refreshDocuments: loadDocuments,
    submitText,
    submitPdf,
    removeDocument,
    clearFeedback,
  };
}

