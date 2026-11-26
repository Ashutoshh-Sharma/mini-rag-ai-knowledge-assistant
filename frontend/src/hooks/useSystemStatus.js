import { useCallback, useEffect, useRef, useState } from "react";
import { fetchSystemStatus } from "../services/api";

export function useSystemStatus() {
  const [data, setData] = useState(null);
  const [status, setStatus] = useState("loading");
  const [error, setError] = useState(null);
  const controllerRef = useRef(null);

  const loadStatus = useCallback(async () => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;

    setStatus("loading");
    setError(null);

    try {
      const payload = await fetchSystemStatus(controller.signal);
      setData(payload);
      setStatus("loaded");
    } catch (err) {
      if (err.name === "AbortError") {
        return;
      }
      setData(null);
      setError(err.message || "Unable to reach backend configuration endpoint.");
      setStatus("error");
    }
  }, []);

  useEffect(() => {
    loadStatus();
    return () => controllerRef.current?.abort();
  }, [loadStatus]);

  return { data, status, error, refresh: loadStatus };
}

