import { createContext, useContext } from "react";
import type { RefObject } from "react";

/**
 * Dedicated DOM overlay used as the drei <Html> portal target. Keeping labels
 * in an app-managed overlay (not inside R3F's canvas wrapper) avoids DOM
 * reconciliation conflicts when labels mount/unmount during seek/restart.
 */
export const LabelPortalContext = createContext<RefObject<HTMLElement> | null>(null);

export function useLabelPortal(): RefObject<HTMLElement> | null {
  return useContext(LabelPortalContext);
}
