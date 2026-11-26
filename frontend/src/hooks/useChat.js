import { useCallback, useEffect, useRef, useState } from "react";
import { queryChat } from "../services/api";

function makeMessageId() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `msg-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function useChat() {
  const [messages, setMessages] = useState([]);
  const [isQuerying, setIsQuerying] = useState(false);
  const [selectedMessageId, setSelectedMessageId] = useState(null);
  const controllerRef = useRef(null);

  useEffect(() => {
    return () => controllerRef.current?.abort();
  }, []);

  const sendQuestion = useCallback(async ({ question, topK }) => {
    const trimmed = question.trim();
    if (!trimmed) {
      return false;
    }

    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;

    const userMsg = {
      id: makeMessageId(),
      role: "user",
      content: trimmed,
      createdAt: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setIsQuerying(true);

    try {
      const response = await queryChat(
        { question: trimmed, topK },
        controller.signal
      );
      const assistantMsg = {
        id: makeMessageId(),
        role: "assistant",
        content: response.answer,
        createdAt: new Date().toISOString(),
        response,
        error: null,
      };
      setMessages((prev) => [...prev, assistantMsg]);
      setSelectedMessageId(assistantMsg.id);
      return true;
    } catch (err) {
      if (err.name === "AbortError") {
        return false;
      }
      const errorMsg = {
        id: makeMessageId(),
        role: "assistant",
        content: "",
        createdAt: new Date().toISOString(),
        response: null,
        error: err.message || "Unable to complete question-answering request.",
      };
      setMessages((prev) => [...prev, errorMsg]);
      setSelectedMessageId(errorMsg.id);
      return false;
    } finally {
      setIsQuerying(false);
    }
  }, []);

  const startNewConversation = useCallback(() => {
    controllerRef.current?.abort();
    setIsQuerying(false);
    setMessages([]);
    setSelectedMessageId(null);
  }, []);

  const selectedAssistantMessage =
    messages.find(
      (msg) => msg.id === selectedMessageId && msg.role === "assistant"
    ) ||
    [...messages].reverse().find((msg) => msg.role === "assistant") ||
    null;

  return {
    messages,
    isQuerying,
    selectedMessageId: selectedAssistantMessage?.id || null,
    selectedAssistantMessage,
    setSelectedMessageId,
    sendQuestion,
    startNewConversation,
  };
}

