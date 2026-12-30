/**
 * Client for the shared (multiplayer) leaderboard.
 *
 * When a run finishes, its score is published to /api/leaderboard under the
 * player's chosen display name and compared against everyone else's. The
 * name and the player's own published run ids are kept in localStorage.
 * Anything beyond name + score + gates is never sent. If the endpoint is
 * not configured yet (owner hasn't connected the database) or the network
 * is unavailable, publishing reports "unavailable"/"error" and the game
 * keeps the run in the on-device board instead — play never blocks on this.
 */
export interface RemoteEntry {
  name: string;
  score: number;
  mode: "classic" | "live" | "training" | "quantize";
  levelIndex: number;
  right: number;
  total: number;
  date: number;
  runId: string;
}

export type PublishState = "idle" | "publishing" | "published" | "unavailable" | "error";

export type PublishResult =
  | { status: "published"; duplicate: boolean; rank: number | null }
  | { status: "unavailable" }
  | { status: "error" };

const NAME_KEY = "nt-player-name";
const MY_RUNS_KEY = "nt-my-runs";
const MAX_MY_RUNS = 100;
export const MAX_NAME_LENGTH = 20;

export function getPlayerName(): string {
  try {
    return localStorage.getItem(NAME_KEY) ?? "";
  } catch {
    return "";
  }
}

export function setPlayerName(name: string) {
  try {
    localStorage.setItem(NAME_KEY, name.trim().slice(0, MAX_NAME_LENGTH));
  } catch {
    // Private browsing: the name lasts for this visit only.
  }
}

export function loadMyRunIds(): string[] {
  try {
    const raw = localStorage.getItem(MY_RUNS_KEY);
    const parsed = raw ? (JSON.parse(raw) as unknown) : [];
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === "string") : [];
  } catch {
    return [];
  }
}

export function rememberMyRun(runId: string): string[] {
  const next = [runId, ...loadMyRunIds().filter((id) => id !== runId)].slice(0, MAX_MY_RUNS);
  try {
    localStorage.setItem(MY_RUNS_KEY, JSON.stringify(next));
  } catch {
    // Private browsing: highlights last for this visit only.
  }
  return next;
}

/** Unique id per finished run; the server dedupes on it. */
export function newRunId(): string {
  try {
    if (typeof crypto !== "undefined" && "randomUUID" in crypto) return crypto.randomUUID();
  } catch {
    // Fall through to the manual id below.
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}${Math.random().toString(36).slice(2, 10)}`;
}

const ENDPOINT = "/api/leaderboard";

/** Fetch the published board for a mode. `configured:false` means the owner
 *  hasn't connected the database yet (or we're offline / in local dev). */
export async function fetchGlobalBoard(mode: "classic" | "live" | "training" | "quantize", limit = 10): Promise<{ configured: boolean; entries: RemoteEntry[] }> {
  try {
    const res = await fetch(`${ENDPOINT}?mode=${mode}&limit=${limit}`, { headers: { Accept: "application/json" } });
    const data = (await res.json().catch(() => null)) as { configured?: boolean; entries?: RemoteEntry[] } | null;
    if (!data || !data.configured || !Array.isArray(data.entries)) return { configured: false, entries: [] };
    return { configured: true, entries: data.entries };
  } catch {
    return { configured: false, entries: [] };
  }
}

/** Publish one finished run. Never throws. */
export async function publishScore(entry: RemoteEntry): Promise<PublishResult> {
  try {
    const res = await fetch(ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(entry),
    });
    if (res.status === 503) return { status: "unavailable" };
    const data = (await res.json().catch(() => null)) as { ok?: boolean; duplicate?: boolean; rank?: number | null } | null;
    if (res.ok && data?.ok) return { status: "published", duplicate: !!data.duplicate, rank: typeof data.rank === "number" ? data.rank : null };
    return { status: "error" };
  } catch {
    return { status: "error" };
  }
}
