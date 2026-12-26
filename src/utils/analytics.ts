// Thin wrapper around Vercel Analytics' `track`. Imported lazily so the
// analytics script isn't pulled into the game bundle directly — the SDK is
// loaded by the <Analytics/> component in main.tsx.
type Track = (event: string, props?: Record<string, string | number | boolean>) => void;

let va: { track: Track } | null = null;
try {
  // @ts-ignore - injected by @vercel/analytics at runtime
  va = (window as { va?: { track: Track } }).va ?? null;
} catch {
  va = null;
}

/** Best-effort unique session id, rotated when the tab is closed. */
let sid: string | null = null;
export function sessionId() {
  if (sid) return sid;
  try {
    const existing = sessionStorage.getItem("nt-sid");
    if (existing) {
      sid = existing;
    } else {
      sid = Math.random().toString(36).slice(2) + Date.now().toString(36);
      sessionStorage.setItem("nt-sid", sid);
    }
  } catch {
    sid = "anon";
  }
  return sid;
}

export function track(event: string, props: Record<string, string | number | boolean> = {}) {
  try {
    const all = { sid: sessionId(), ...props };
    va?.track?.(event, all);
    // Best effort, fall back to a beacon so we still see events in dev.
    if (import.meta.env.DEV) console.log("track", event, all);
  } catch {
    /* analytics never break the game */
  }
}
