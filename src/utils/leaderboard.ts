/**
 * On-device best-runs history.
 *
 * These entries live in this browser's localStorage. They double as the
 * fallback shown on the title screen until the shared (global) leaderboard
 * database is connected — see remoteBoard.ts and api/leaderboard.mjs.
 * Owner-only operational analytics are separate: Vercel Analytics, visible
 * only in the owner's Vercel dashboard.
 */
export interface RunEntry {
  score: number;
  mode: "classic" | "live" | "training" | "quantize";
  levelIndex: number;
  right: number;
  total: number;
  /** Epoch ms when the run ended. */
  date: number;
}

const KEY = "nt-leaderboard";
const MAX_ENTRIES = 10;

export function loadBoard(): RunEntry[] {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (e): e is RunEntry =>
        !!e && typeof e === "object" && typeof (e as RunEntry).score === "number" && ((e as RunEntry).mode === "classic" || (e as RunEntry).mode === "live" || (e as RunEntry).mode === "training" || (e as RunEntry).mode === "quantize"),
    );
  } catch {
    return [];
  }
}

/** Records a finished run, returns the updated top-10 board. */
export function recordRun(entry: RunEntry): RunEntry[] {
  const next = [...loadBoard(), entry].sort((a, b) => b.score - a.score).slice(0, MAX_ENTRIES);
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Private browsing: the board lasts for this visit only (state still updates).
  }
  return next;
}
