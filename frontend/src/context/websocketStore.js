import { createContext } from "react";

// The context value lives in its own module so the provider file only exports a
// component (Fast Refresh) and the hooks can live without importing the provider.
export const WebSocketContext = createContext({
  connected: false,
  send: () => false,
  addListener: () => () => {},
});
