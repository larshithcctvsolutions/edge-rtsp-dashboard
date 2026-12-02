import { useContext, useEffect, useRef } from "react";
import { WebSocketContext } from "../context/websocketStore";

export function useWebSocket() {
  return useContext(WebSocketContext);
}

export function useWebSocketEvent(handler) {
  const { addListener } = useContext(WebSocketContext);
  const handlerRef = useRef(handler);

  // Keep the latest handler without assigning the ref during render.
  useEffect(() => {
    handlerRef.current = handler;
  });

  useEffect(() => {
    if (!addListener) return;
    const unsubscribe = addListener((data) => {
      if (handlerRef.current) {
        handlerRef.current(data);
      }
    });
    return unsubscribe;
  }, [addListener]);
}
