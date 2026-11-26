import { useCallback, useEffect, useRef, useState } from "react";
import { fetchHealth } from "../services/api";

export function useHealthCheck() {
  const [data, setData] = useState(null);
  const [status, setStatus] = useState("loading");
  const [error, setError] = useState(null);
  const controllerRef = useRef(null);

  const checkHealth = useCallback(async () => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;

    setStatus("loading");
    setError(null);

    try {
      const payload = await fetchHealth(controller.signal);
      setData(payload);
      setStatus("healthy");
    } catch (err) {
      if (err.name === "AbortError") {
        return;
      }
      setData(null);
      setError(err.message || "Unable to reach backend");
      setStatus("error");
    }
  }, []);

  useEffect(() => {
    checkHealth();
    return () => controllerRef.current?.abort();
  }, [checkHealth]);

  return { data, status, error, refresh: checkHealth };
}

