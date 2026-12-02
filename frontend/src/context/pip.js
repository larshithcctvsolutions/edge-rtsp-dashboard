import { createContext, useContext } from "react";
export const PiPContext = createContext(null);
export function usePiP() { return useContext(PiPContext); }
