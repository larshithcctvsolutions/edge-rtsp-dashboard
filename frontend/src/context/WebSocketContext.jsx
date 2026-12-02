import React, { useEffect, useRef, useState, useCallback } from "react";
import { WebSocketContext } from "./websocketStore";

export function WebSocketProvider({ children }) {
  const [connected, setConnected] = useState(false);
  const listenersRef = useRef(new Set());
  const wsRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const reconnectDelayRef = useRef(3000);
  const disposedRef = useRef(false);

  const notifyListeners = useCallback((data) => {
    listenersRef.current.forEach((listener) => {
      try {
        listener(data);
      } catch (err) {
        console.error("[WS] Listener dispatch error:", err);
      }
    });
  }, []);

  useEffect(() => {
    disposedRef.current = false;

    function connect() {
      if (disposedRef.current) return;
      try {
        const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
        const wsUrl = `${proto}//${window.location.host}/ws/v1/stream`;
        const ws = new WebSocket(wsUrl);
        wsRef.current = ws;

        ws.onopen = () => {
          if (disposedRef.current) {
            try { ws.close(); } catch {}
            return;
          }
          reconnectDelayRef.current = 3000;
          setConnected(true);
          window.dispatchEvent(new CustomEvent("ws:status", { detail: true }));
        };

        ws.onmessage = (event) => {
          try {
            const data = JSON.parse(event?.data || "{}");
            notifyListeners(data);
          } catch {
            // Ignore unparseable or ping frames
          }
        };

        ws.onclose = () => {
          wsRef.current = null;
          setConnected(false);
          window.dispatchEvent(new CustomEvent("ws:status", { detail: false }));
          if (!disposedRef.current) {
            reconnectTimerRef.current = setTimeout(connect, reconnectDelayRef.current);
            reconnectDelayRef.current = Math.min(reconnectDelayRef.current * 2, 30000);
          }
        };

        ws.onerror = () => {
          try { ws.close(); } catch {}
        };
      } catch {
        setConnected(false);
        window.dispatchEvent(new CustomEvent("ws:status", { detail: false }));
        if (!disposedRef.current) {
          reconnectTimerRef.current = setTimeout(connect, reconnectDelayRef.current);
          reconnectDelayRef.current = Math.min(reconnectDelayRef.current * 2, 30000);
        }
      }
    }

    connect();

    return () => {
      disposedRef.current = true;
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      if (wsRef.current) {
        wsRef.current.onclose = null;
        try { wsRef.current.close(); } catch {}
        wsRef.current = null;
      }
      setConnected(false);
      window.dispatchEvent(new CustomEvent("ws:status", { detail: false }));
    };
  }, [notifyListeners]);

  const addListener = useCallback((fn) => {
    listenersRef.current.add(fn);
    return () => {
      listenersRef.current.delete(fn);
    };
  }, []);

  const send = useCallback((data) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      try {
        const payload = typeof data === "string" ? data : JSON.stringify(data);
        wsRef.current.send(payload);
        return true;
      } catch (err) {
        console.error("[WS] Send error:", err);
      }
    }
    return false;
  }, []);

  return (
    <WebSocketContext.Provider value={{ connected, send, addListener }}>
      {children}
    </WebSocketContext.Provider>
  );
}
