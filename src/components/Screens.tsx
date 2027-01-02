import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { GateLogEntry, Snapshot } from "../game/engine";
import { getLiveLevel, getQuantizeLevel, getTrainingLevel, LIVE_LEVELS, nextCandidates, QUANTIZE_LEVELS, TRAINING_LEVELS, type LiveStrategy } from "../game/liverun";
import { randomSeed, type LiveTopic } from "../game/livemodel";
import { getLevel } from "../game/levels";
import { cn } from "../utils/cn";
import type { RunEntry } from "../utils/leaderboard";
import { fetchGlobalBoard, MAX_NAME_LENGTH, type PublishState, type RemoteEntry } from "../utils/remoteBoard";
import { ContextLine } from "./Hud";

function Primary({ children, onClick, wait = 0 }: { children: ReactNode; onClick: () => void; wait?: number }) {
  const ref = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (window.matchMedia("(pointer: coarse)").matches) return;
    const t = setTimeout(() => ref.current?.focus({ preventScroll: true }), wait);
    return () => clearTimeout(t);
  }, [wait]);
  return (
    <button
      ref={ref}
      type="button"
      onClick={onClick}
      className="min-h-14 rounded-xl bg-ink px-7 text-xl font-extrabold text-white hover:bg-sun hover:text-ink active:translate-y-px"
    >
      {children}
    </button>
  );
}

function Secondary({ children, onClick }: { children: ReactNode; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="min-h-14 rounded-xl border-2 border-ink px-5 text-lg font-bold hover:bg-ink hover:text-white active:translate-y-px"
    >
      {children}
    </button>
  );
}

function Key({ children }: { children: ReactNode }) {
  return <kbd className="inline-grid h-7 min-w-7 place-items-center rounded-md border-2 border-ink px-1.5 font-sans text-sm font-bold">{children}</kbd>;
}

function Controls({ touch }: { touch: boolean }) {
  const rows: [string, ReactNode][] = touch
    ? [
        ["Change lane", "Swipe left or right, or tap a side"],
        ["Jump", "Swipe up"],
        ["Duck", "Swipe down"],
      ]
    : [
        ["Change lane", <><Key>←</Key> <Key>→</Key> or <Key>A</Key> <Key>D</Key></>],
        ["Jump", <><Key>↑</Key> or <Key>Space</Key></>],
        ["Duck", <><Key>↓</Key> or <Key>S</Key></>],
        ["Pause, sound", <><Key>P</Key> <Key>M</Key></>],
      ];
  return (
    <dl className="grid grid-cols-[auto_1fr] items-center gap-x-5 gap-y-2 text-base">
      {rows.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="font-bold">{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Small looping preview: tokens appear one at a time, then restart. */
function TypingPreview({ tokens, speed = 480, mono = false }: { tokens: string[]; speed?: number; mono?: boolean }) {
  const [n, setN] = useState(1);
  useEffect(() => {
    const id = setInterval(() => setN((v) => (v >= tokens.length ? 0 : v + 1)), speed);
    return () => clearInterval(id);
  }, [tokens, speed]);
  return (
    <p className={cn("min-h-10 text-sm leading-snug font-bold break-words", mono && "font-mono text-xs")}>
      {tokens.slice(0, n).join("")}
      <span className="animate-pulse">▍</span>
    </p>
  );
}

/** Training preview: the loss ticking down across epochs. */
function LossPreview() {
  const [loss, setLoss] = useState(2.4);
  useEffect(() => {
    const id = setInterval(() => setLoss((v) => (v <= 0.32 ? 2.4 : v * 0.86)), 520);
    return () => clearInterval(id);
  }, []);
  return (
    <div className="min-h-10">
      <p className="text-sm font-bold">loss {loss.toFixed(2)} ↓</p>
      <div className="mt-1.5 h-2 rounded bg-ink/15">
        <div className="h-full rounded bg-ink transition-all duration-500" style={{ width: `${Math.max(6, Math.min(100, (loss / 2.4) * 100))}%` }} />
      </div>
    </div>
  );
}

/** Topic preview: a real opening from the in-browser model, typed out live. */
function TopicPreview({ topic }: { topic: LiveTopic }) {
  const tokens = useMemo(() => {
    const toks = randomSeed(Math.random, topic);
    const ctx = [...toks];
    for (let i = 0; i < 6; i++) {
      const t = nextCandidates(ctx, Math.random, "greedy")[0]?.token;
      if (!t) break;
      ctx.push(t);
      toks.push(t);
      if (t.trim() === ".") break;
    }
    return toks;
  }, [topic]);
  return <TypingPreview tokens={tokens} speed={520} />;
}

function ModeCard({ active, onClick, icon, title, sub, children }: { active: boolean; onClick: () => void; icon: ReactNode; title: string; sub: string; children: ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={cn(
        "flex flex-col gap-1.5 rounded-xl border-2 p-3 text-left transition",
        active ? "border-ink bg-sun" : "border-ink/25 hover:border-ink/60",
      )}
    >
      <div className="flex items-center gap-1.5 text-base font-extrabold">{icon}{title}</div>
      <div className="text-xs leading-snug font-semibold text-balance">{sub}</div>
      <div className="mt-1 w-full border-t-2 border-ink/10 pt-1.5">{children}</div>
    </button>
  );
}

export function TitleScreen({
  best,
  liveUnlocked,
  board,
  playerName,
  onPlayerName,
  myRunIds,
  touch,
  onLive,
  trainingUnlocked,
  quantizeUnlocked,
  liveStrategy,
  onLiveStrategy,
  liveTopic,
  onLiveTopic,
  onTraining,
  onQuantize,
}: {
  best: number;
  liveUnlocked: number;
  board: RunEntry[];
  playerName: string;
  onPlayerName: (name: string) => void;
  myRunIds: string[];
  touch: boolean;
  onLive: (level: number) => void;
  trainingUnlocked: number;
  quantizeUnlocked: number;
  liveStrategy: LiveStrategy;
  onLiveStrategy: (strategy: LiveStrategy) => void;
  liveTopic: LiveTopic;
  onLiveTopic: (topic: LiveTopic) => void;
  onTraining: (level: number) => void;
  onQuantize: (level: number) => void;
}) {
  const nextLive = Math.min(liveUnlocked, LIVE_LEVELS.length - 1);
  const nextTraining = Math.min(trainingUnlocked, TRAINING_LEVELS.length - 1);
  const nextQuantize = Math.min(quantizeUnlocked, QUANTIZE_LEVELS.length - 1);
  const [tab, setTab] = useState<"infer" | "training" | "quantize">("infer");
  return (
    <main className="absolute inset-x-0 bottom-0 top-[34%] overflow-y-auto bg-white landscape:inset-y-0 landscape:right-auto landscape:w-[min(27rem,48vw)]">
      <div className="flex min-h-full flex-col gap-5 p-5 pb-[max(1.25rem,env(safe-area-inset-bottom))] sm:gap-6 sm:p-8">
        <div>
          <h1 className="wide text-5xl leading-[0.92] font-black tracking-tight sm:text-6xl">
            Next
            <br />
            Token
          </h1>
          <p className="mt-4 max-w-[38ch] text-lg leading-snug">
            You are a piece of text inside a language model. Run the whole network, come out as one new token, then go around again.
          </p>
        </div>

        <div role="group" aria-label="Game mode" className="grid grid-cols-3 gap-2">
          <ModeCard active={tab === "infer"} onClick={() => setTab("infer")} icon={<span aria-hidden>✨</span>} title="Infer" sub="Run a trained model.">
            <TypingPreview tokens={["The", " cat", " sat", " on", " the", " warm", " mat", "."]} />
          </ModeCard>
          <ModeCard active={tab === "training"} onClick={() => setTab("training")} icon={<span aria-hidden>🎓</span>} title="Training" sub="Train it until the loss falls.">
            <LossPreview />
          </ModeCard>
          <ModeCard active={tab === "quantize"} onClick={() => setTab("quantize")} icon={<span aria-hidden>🗜️</span>} title="Quantize" sub="Compress weights, check drift.">
            <TypingPreview mono tokens={["0.73→0.72 ", "-1.24→-1.25 ", "0.08→0.08 ", "+0.41→0.42"]} />
          </ModeCard>
        </div>

        {tab === "infer" ? (
          <>
            <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
              <Primary onClick={() => onLive(nextLive)}>{`Level ${nextLive + 1}`}</Primary>
              {best > 0 && (
                <div className="leading-tight">
                  <div className="text-sm font-semibold">Best score</div>
                  <div className="text-2xl font-extrabold">{best.toLocaleString("en-US")}</div>
                </div>
              )}
            </div>
            <p className="text-base leading-snug">
              The gates at the Sample stage come from a small 4-gram language model running entirely in your browser — no server, no key, no cost. It predicts
              the next token from the tokens so far, your pick is fed back in, and the sentence is written live, token by token. Sampling picks each token; generation is the whole loop repeating, one token at a time. Each level is longer, faster
              and more crowded than the last.
            </p>
            <Controls touch={touch} />
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-extrabold tracking-wide">Sampling</span>
              {(["greedy", "balanced", "wild"] as LiveStrategy[]).map((st) => (
                <button
                  key={st}
                  type="button"
                  aria-pressed={liveStrategy === st}
                  onClick={() => onLiveStrategy(st)}
                  className={cn("min-h-11 rounded-xl border-2 px-3 text-base font-extrabold capitalize", liveStrategy === st ? "border-ink bg-sun" : "border-ink/25 hover:border-ink/60")}
                >
                  {st}
                </button>
              ))}
            </div>
            <div>
              <span className="text-sm font-extrabold tracking-wide">Path</span>
              <div className="mt-2 grid grid-cols-2 gap-2">
                {(["story", "code", "critters", "model"] as LiveTopic[]).map((tp) => (
                  <button
                    key={tp}
                    type="button"
                    aria-pressed={liveTopic === tp}
                    onClick={() => onLiveTopic(tp)}
                    className={cn("rounded-xl border-2 p-3 text-left transition", liveTopic === tp ? "border-ink bg-sun" : "border-ink/25 hover:border-ink/60")}
                  >
                    <div className="text-base font-extrabold capitalize">{tp}</div>
                    <TopicPreview topic={tp} />
                  </button>
                ))}
              </div>
            </div>
            <div className="rounded-xl bg-sun/60 p-4 text-sm leading-snug font-semibold">
              Clear a level by writing its whole sentence. You lose coherence when you pick an improbable token or hit a black block. Your score carries into the
              next level.
            </div>
            <p className="text-sm leading-snug text-ink/75">
              Simplified, honestly: one pass here stands in for dozens of layers and many attention heads, the past is replayed rather than read from a KV
              cache, and taking the top token is greedy decoding — real systems often sample from the probabilities instead.
            </p>
            <nav aria-label="Live levels" className="mt-auto">
              <ol className="divide-y-2 divide-ink/10 border-y-2 border-ink/10">
                {LIVE_LEVELS.map((l, i) => {
                  const open = i <= liveUnlocked;
                  return (
                    <li key={l.name}>
                      <button
                        type="button"
                        disabled={!open}
                        onClick={() => onLive(i)}
                        className={cn(
                          "flex min-h-11 w-full items-center gap-3 px-1 text-left text-base font-bold",
                          open ? "hover:bg-sun" : "cursor-not-allowed text-ink/60",
                        )}
                      >
                        <span className="w-4">{i + 1}</span>
                        <span className="flex-1">{l.name}</span>
                        <span className="text-sm font-semibold">{l.passes} tokens</span>
                        {!open && <span className="text-sm font-semibold">Locked</span>}
                      </button>
                    </li>
                  );
                })}
              </ol>
            </nav>
          </>
        ) : tab === "training" ? (
          <>
            <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
              <Primary onClick={() => onTraining(nextTraining)}>{`Level ${nextTraining + 1}`}</Primary>
              {best > 0 && (
                <div className="leading-tight">
                  <div className="text-sm font-semibold">Best score</div>
                  <div className="text-2xl font-extrabold">{best.toLocaleString("en-US")}</div>
                </div>
              )}
            </div>
            <p className="text-base leading-snug">
              Train a model on one target sentence until the loss falls: embed + position, attend, feed-forward, then the head
              predicts — ground truth is fed back each epoch (teacher forcing), so only the loss moves.
            </p>
            <Controls touch={touch} />
            <div className="rounded-xl bg-sun/60 p-4 text-sm leading-snug font-semibold">
              Every epoch makes the same prediction again. Right picks cut the loss; wrong picks raise it — finish with the lowest loss you can.
            </div>
            <nav aria-label="Training levels" className="mt-auto">
              <ol className="divide-y-2 divide-ink/10 border-y-2 border-ink/10">
                {TRAINING_LEVELS.map((l, i) => {
                  const open = i <= trainingUnlocked;
                  return (
                    <li key={l.name}>
                      <button
                        type="button"
                        disabled={!open}
                        onClick={() => onTraining(i)}
                        className={cn(
                          "flex min-h-11 w-full items-center gap-3 px-1 text-left text-base font-bold",
                          open ? "hover:bg-sun" : "cursor-not-allowed text-ink/60",
                        )}
                      >
                        <span className="w-4">{i + 1}</span>
                        <span className="flex-1">{l.name}</span>
                        <span className="text-sm font-semibold">{l.passes} tokens</span>
                        {!open && <span className="text-sm font-semibold">Locked</span>}
                      </button>
                    </li>
                  );
                })}
              </ol>
            </nav>
          </>
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
              <Primary onClick={() => onQuantize(nextQuantize)}>{`Level ${nextQuantize + 1}`}</Primary>
              {best > 0 && (
                <div className="leading-tight">
                  <div className="text-sm font-semibold">Best score</div>
                  <div className="text-2xl font-extrabold">{best.toLocaleString("en-US")}</div>
                </div>
              )}
            </div>
            <p className="text-base leading-snug">
              Take a trained model and shrink it without wrecking it: round the weights to a grid, clip the outliers, store
              small ints, then run a quality check. You produce the quantized model chunk by chunk — the results screen shows the artifact you built.
            </p>
            <Controls touch={touch} />
            <div className="rounded-xl bg-sun/60 p-4 text-sm leading-snug font-semibold">
              Each pass compresses one chunk. Pick the value that fits the range, and finish with the output closest to the
              full-precision original.
            </div>
            <nav aria-label="Quantize levels" className="mt-auto">
              <ol className="divide-y-2 divide-ink/10 border-y-2 border-ink/10">
                {QUANTIZE_LEVELS.map((l, i) => {
                  const open = i <= quantizeUnlocked;
                  return (
                    <li key={l.name}>
                      <button
                        type="button"
                        disabled={!open}
                        onClick={() => onQuantize(i)}
                        className={cn(
                          "flex min-h-11 w-full items-center gap-3 px-1 text-left text-base font-bold",
                          open ? "hover:bg-sun" : "cursor-not-allowed text-ink/60",
                        )}
                      >
                        <span className="w-4">{i + 1}</span>
                        <span className="flex-1">{l.name}</span>
                        <span className="text-sm font-semibold">{l.passes} tokens</span>
                        {!open && <span className="text-sm font-semibold">Locked</span>}
                      </button>
                    </li>
                  );
                })}
              </ol>
            </nav>
          </>
        )}
        <GlobalBoardSection boardMode={tab === "training" ? "training" : tab === "quantize" ? "quantize" : "live"} localBoard={board} playerName={playerName} onPlayerName={onPlayerName} myRunIds={myRunIds} />
      </div>
    </main>
  );
}

/** Props for publishing the just-finished run to the global board. */
export interface PublishProps {
  playerName: string;
  onPlayerName: (name: string) => void;
  onPublish: (name: string) => void;
  publishState: PublishState;
  publishRank: number | null;
}

/** The published, everyone-compared board for the selected mode. Falls back
 *  to this device's best runs until the owner connects the database. */
function GlobalBoardSection({
  boardMode,
  localBoard,
  playerName,
  onPlayerName,
  myRunIds,
}: {
  boardMode: "classic" | "live" | "training" | "quantize";
  localBoard: RunEntry[];
  playerName: string;
  onPlayerName: (name: string) => void;
  myRunIds: string[];
}) {
  const [configured, setConfigured] = useState<boolean | null>(null);
  const [entries, setEntries] = useState<RemoteEntry[]>([]);
  useEffect(() => {
    let dead = false;
    setConfigured(null);
    void fetchGlobalBoard(boardMode, 10).then((r) => {
      if (dead) return;
      setConfigured(r.configured);
      setEntries(r.entries);
    });
    return () => {
      dead = true;
    };
  }, [boardMode]);

  const mine = new Set(myRunIds);
  return (
    <section aria-label="Global leaderboard" className="rounded-xl bg-ink/5 p-4">
      <h2 className="text-sm font-extrabold tracking-wide">GLOBAL LEADERBOARD — {boardMode === "live" ? "LIVE" : boardMode === "training" ? "TRAINING" : boardMode === "quantize" ? "QUANTIZE" : "CLASSIC"}</h2>
      <label className="mt-3 flex items-center gap-2 text-sm font-semibold">
        <span className="shrink-0">Playing as</span>
        <input
          value={playerName}
          onChange={(e) => onPlayerName(e.target.value)}
          placeholder="Your name"
          maxLength={MAX_NAME_LENGTH}
          aria-label="Your leaderboard name"
          className="min-h-11 w-full min-w-0 rounded-lg border-2 border-ink/30 bg-white px-3 text-base font-bold focus:border-ink focus:outline-none"
        />
      </label>
      <p className="mt-1 text-xs font-semibold text-ink/55">Finished runs publish under this name and are compared with everyone else's.</p>
      {configured === null && <p className="mt-3 text-sm font-semibold text-ink/60">Loading published scores…</p>}
      {configured === false && (
        <>
          <p className="mt-3 text-sm font-semibold text-ink/60">The global board is being connected. Best runs on this device:</p>
          {localBoard.length > 0 ? (
            <ol className="mt-2 flex flex-col gap-1 text-sm font-semibold">
              {localBoard.slice(0, 5).map((e, i) => (
                <li key={`${e.date}-${i}`} className="flex items-baseline gap-2">
                  <span className="w-6 shrink-0">{i + 1}.</span>
                  <span className="narrow text-base font-extrabold">{e.score.toLocaleString("en-US")}</span>
                  <span className="flex-1">{e.mode === "live" ? `Live level ${e.levelIndex + 1}` : e.mode === "training" ? `Training level ${e.levelIndex + 1}` : e.mode === "quantize" ? `Quantize level ${e.levelIndex + 1}` : `Classic level ${e.levelIndex + 1}`}</span>
                  <span className="text-ink/60">{e.right}/{e.total}</span>
                  <span className="text-ink/60">{new Date(e.date).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}</span>
                </li>
              ))}
            </ol>
          ) : (
            <p className="mt-2 text-sm font-semibold">Finish a run to set a score.</p>
          )}
        </>
      )}
      {configured === true && entries.length === 0 && (
        <p className="mt-3 text-sm font-semibold text-ink/60">
          No scores published yet in {boardMode === "live" ? "Live" : boardMode === "training" ? "Training" : boardMode === "quantize" ? "Quantize" : "Classic"} — finish a run and be the first.
        </p>
      )}
      {configured === true && entries.length > 0 && (
        <ol className="mt-3 flex flex-col gap-1 text-sm font-semibold">
          {entries.map((e, i) => (
            <li key={e.runId || `${e.name}-${e.date}-${i}`} className={cn("flex items-baseline gap-2 rounded px-1", mine.has(e.runId) && "bg-sun/70")}>
              <span className="w-6 shrink-0">{i + 1}.</span>
              <span className="min-w-0 flex-1 truncate">{e.name}</span>
              <span className="narrow text-base font-extrabold">{e.score.toLocaleString("en-US")}</span>
              <span className="text-ink/60">Lv {e.levelIndex + 1}</span>
              <span className="text-ink/60">
                {e.right}/{e.total}
              </span>
              <span className="text-ink/60">{e.date ? new Date(e.date).toLocaleDateString("en-GB", { day: "numeric", month: "short" }) : ""}</span>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

/** name + Publish block on the end screens. */
function PublishScore({ s, playerName, onPlayerName, onPublish, publishState, publishRank }: { s: Snapshot } & PublishProps) {
  const [draft, setDraft] = useState(playerName);
  const modeLabel = s.mode === "live" ? "Live" : s.mode === "training" ? "Training" : s.mode === "quantize" ? "Quantize" : "Classic";
  if (publishState === "published") {
    return (
      <p className="text-base font-bold" role="status">
        ✓ Published — #{publishRank ?? "—"} on the global {modeLabel} board.
      </p>
    );
  }
  if (publishState === "unavailable") {
    return <p className="text-sm font-semibold text-ink/60">The global board isn't connected yet — this score is saved on this device.</p>;
  }
  const name = draft.trim();
  const publishing = publishState === "publishing";
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <input
          value={draft}
          onChange={(e) => setDraft(e.target.value.slice(0, MAX_NAME_LENGTH))}
          placeholder="Leaderboard name"
          aria-label="Leaderboard name"
          maxLength={MAX_NAME_LENGTH}
          disabled={publishing}
          className="min-h-11 min-w-0 flex-1 rounded-xl border-2 border-ink bg-white px-3 text-base font-bold placeholder:text-ink/40 focus:outline-none disabled:opacity-60"
        />
        <button
          type="button"
          disabled={publishing || name.length < 2}
          onClick={() => {
            onPlayerName(name);
            onPublish(name);
          }}
          className="min-h-11 rounded-xl border-2 border-ink bg-sun px-4 text-base font-extrabold hover:bg-ink hover:text-white active:translate-y-px disabled:cursor-not-allowed disabled:opacity-50"
        >
          {publishing ? "Publishing…" : "Publish score"}
        </button>
      </div>
      <p className="mt-1 text-sm font-semibold text-ink/60">
        {publishState === "error" ? "Couldn't publish — check the name and try again." : "Published scores are compared against everyone else on the global board."}
      </p>
    </div>
  );
}

const GATE_KIND_LABEL: Record<GateLogEntry["kind"], string> = {
  tokenize: "Tokenize",
  attend: "Attend",
  sample: "Sample",
};

const GATE_KIND_NOTE: Record<GateLogEntry["kind"], string> = {
  tokenize: "Wrong split of the text into pieces.",
  attend: "Attended to the wrong earlier word.",
  sample: "Unlikely token — the top pick was different.",
};

/** Probability label like " (54%)" when the gate carried real probabilities. */
function pctLabel(weights: number[], i: number): string {
  const clean = weights.map((w) => (Number.isFinite(w) ? w : 0));
  const total = clean.reduce((a, b) => a + b, 0);
  if (total < 0.5 || total > 1.5 || !clean[i]) return "";
  return ` (${Math.round((clean[i] / total) * 100)}%)`;
}

/** Every gate the player got wrong, in the order it happened — the debrief
 *  on both end screens, most useful on a failed run. Falls back to the
 *  output-token list if a run has no gate log. */
function MistakeReview({ s }: { s: Snapshot }) {
  const gates = s.recording?.gates ?? [];
  const isTraining = s.mode === "training";
  const isQuantize = s.mode === "quantize";
  const kindLabels = isTraining
    ? { tokenize: "Tokenize", attend: "Attention", sample: "Loss" }
    : isQuantize
      ? { tokenize: "Weights", attend: "Clip", sample: "Check" }
      : GATE_KIND_LABEL;
  const kindNotes = isTraining
    ? { tokenize: "Wrong piece split.", attend: "Wrong token attended to (Q·K scores).", sample: "Prediction raised the loss." }
    : isQuantize
      ? { tokenize: "Wrong piece read.", attend: "Value outside the clipping range.", sample: "Output drifted furthest from the original." }
      : GATE_KIND_NOTE;
  const missed = gates.filter((g) => g.picked !== g.correct);
  const wrongOutput = s.output.filter((o) => !o.ok);
  if (missed.length === 0 && wrongOutput.length === 0) {
    if (gates.length === 0) return null;
    return (
      <section aria-label="Gate review" className="rounded-xl bg-ink/5 p-4">
        <h3 className="text-sm font-extrabold tracking-wide">{s.phase === "over" ? "NO GATE MISTAKES" : "PERFECT GATES"}</h3>
        <p className="mt-1 text-base leading-snug font-semibold">
          {s.phase === "over"
            ? "Your token choices were right — the black blocks ended this run."
            : "Every gate matched the model's top choice."}
        </p>
      </section>
    );
  }
  return (
    <section aria-label="What went wrong" className="rounded-xl bg-ink/5 p-4">
      <h3 className="text-sm font-extrabold tracking-wide">WHAT WENT WRONG</h3>
      <ol className="mt-2 flex flex-col gap-2.5 text-base">
        {missed.map((g, i) => (
          <li key={`${g.kind}-${i}`} className="leading-snug">
            <span className="font-extrabold">{kindLabels[g.kind]}</span>
            <span className="font-semibold text-ink/55"> — {g.ask}</span>
            <div className="font-semibold">
              You picked <span className="font-extrabold">“{g.labels[g.picked] ?? "?"}”{pctLabel(g.weights, g.picked)}</span> — best was{" "}
              <span className="font-extrabold">“{g.labels[g.correct] ?? "?"}”{pctLabel(g.weights, g.correct)}</span>.
            </div>
            <div className="text-sm font-semibold text-ink/60">{kindNotes[g.kind]}</div>
          </li>
        ))}
        {missed.length === 0 &&
          wrongOutput.map((o, i) => (
            <li key={`out-${i}`} className="leading-snug">
              <span className="font-extrabold">Sample</span>
              <div className="font-semibold">
                You picked <span className="font-extrabold">“{o.text}”</span> — best was <span className="font-extrabold">“{o.expected}”</span>.
              </div>
              <div className="text-sm font-semibold text-ink/60">{kindNotes.sample}</div>
            </li>
          ))}
      </ol>
    </section>
  );
}

/** The exact text the run produced: seed prompt pieces followed by the raw
 *  picked tokens (Live), so spacing and punctuation stay as generated. */
export function fullGeneratedSentence(s: Pick<Snapshot, "tokens" | "output" | "recording">): string {
  const rec = s.recording;
  if (rec && rec.mode === "live") {
    const picked = rec.gates.filter((g) => g.kind === "sample").map((g) => g.token ?? g.labels[g.picked] ?? "");
    if (picked.length > 0) return [...rec.startingContext, ...picked].join("").trim();
  }
  let out = s.tokens.join("");
  for (const o of s.output) {
    const label = o.text.trim();
    if (!label) continue;
    if (/^[.,!?;:)\]}”’]/.test(label)) out += label;
    else if (out && !/[\s(\[{“‘]$/.test(out)) out += ` ${label}`;
    else out += label;
  }
  return out.trim();
}

/** One-line recap of this specific run, from its recording/output. */
export function completionRecap(s: Pick<Snapshot, "mode" | "output" | "recording">): string {
  const sampleGates = s.recording?.gates.filter((g) => g.kind === "sample") ?? [];
  const generated = sampleGates.length > 0 ? sampleGates.length : s.output.length;
  const topPicks = sampleGates.length > 0 ? sampleGates.filter((g) => g.picked === g.correct).length : s.output.filter((o) => o.ok).length;
  const inventions = Math.max(0, generated - topPicks);
  const last = s.output[s.output.length - 1]?.text.trim();
  const tail = last ? ` Last pick: “${last}”.` : "";
  if (s.mode === "quantize") {
    return `${generated} outputs · ${topPicks} matched.${tail}`;
  }
  if (s.mode === "training") {
    return `${generated} predictions · ${topPicks} matched.${tail}`;
  }
  if (s.mode === "live") {
    const strat = (s.recording?.strategy ?? "").trim();
    const prefix = strat ? `${strat[0].toUpperCase()}${strat.slice(1)} · ` : "";
    return `${prefix}${generated} tokens generated · ${topPicks} top picks · ${inventions} ${inventions === 1 ? "invention" : "inventions"}.${tail}`;
  }
  return `${generated} tokens written · ${topPicks} matched.${tail}`;
}

/** The just-completed sentence plus a recap of how this run actually went. */
/** Quantize results: the artifact produced during the run (weights before → after). */
function QuantArtifact({ s }: { s: Snapshot }) {
  const q = s.recording?.quant;
  if (!q || !q.entries.length) return null;
  const pairs = q.entries.slice(0, 6).map((e) => `${e.from.toFixed(2)}→${e.to.toFixed(2)}`).join("  ");
  const saved = Math.round((1 - q.bits / 32) * 100);
  return (
    <div className="rounded-xl bg-sun/60 p-4">
      <p className="text-xs font-extrabold tracking-wide">QUANTIZED MODEL · INT{q.bits}</p>
      <p className="mt-1 font-mono text-sm font-bold break-words">
        {pairs} …
      </p>
      <p className="mt-1 text-sm font-semibold">
        {q.entries.length} weights · scale {q.scale.toFixed(3)} · mean error {q.meanErr.toFixed(3)} · size −{saved}%
      </p>
    </div>
  );
}

function CompletionRecap({ s }: { s: Snapshot }) {
  const sentence = fullGeneratedSentence(s);
  if (!sentence) return null;
  return (
    <section aria-label="Completed sentence" className="rounded-xl border-2 border-ink bg-sun/50 p-4">
      <h3 className="text-sm font-extrabold tracking-wide">{s.mode === "live" ? "GENERATED SENTENCE" : s.mode === "training" ? "LEARNED SENTENCE" : s.mode === "quantize" ? "QUANTIZED TEXT" : "COMPLETED SENTENCE"}</h3>
      <p className="mt-1 text-lg leading-snug font-bold whitespace-pre-wrap">“{sentence}”</p>
      <p className="mt-1 text-sm font-semibold text-ink/70">{completionRecap(s)}</p>
    </section>
  );
}

function Panel({ children, label }: { children: ReactNode; label: string }) {
  return (
    <div className="absolute inset-0 grid place-items-center overflow-y-auto p-4">
      <section role="dialog" aria-label={label} className="drop flex w-full max-w-lg flex-col gap-5 rounded-2xl bg-white p-6 sm:p-8">
        {children}
      </section>
    </div>
  );
}

const H2 = ({ children }: { children: ReactNode }) => (
  <h2 className="wide text-3xl leading-none font-black tracking-tight text-balance sm:text-4xl">{children}</h2>
);

export function PauseScreen({
  s,
  touch,
  onResume,
  onRestart,
  onQuit,
}: {
  s: Snapshot;
  touch: boolean;
  onResume: () => void;
  onRestart: () => void;
  onQuit: () => void;
}) {
  const title = s.mode === "live" ? `Live level ${s.levelIndex + 1}: ${getLiveLevel(s.levelIndex).name}` : s.mode === "training" ? `Training ${s.levelIndex + 1}: ${getTrainingLevel(s.levelIndex).name}` : s.mode === "quantize" ? `Quantize ${s.levelIndex + 1}: ${getQuantizeLevel(s.levelIndex).name}` : `Level ${s.levelIndex + 1}: ${getLevel(s.levelIndex).level.name}`;
  return (
    <Panel label="Paused">
      <H2>Paused</H2>
      <p className="text-lg">{title}</p>
      <Controls touch={touch} />
      <div className="flex flex-wrap gap-3">
        <Primary onClick={onResume}>Resume</Primary>
        <Secondary onClick={onRestart}>Restart</Secondary>
        <Secondary onClick={onQuit}>Main menu</Secondary>
      </div>
    </Panel>
  );
}

function Stats({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="grid grid-cols-3 gap-4">
      {rows.map(([k, v]) => (
        <div key={k}>
          <dt className="text-sm font-semibold">{k}</dt>
          <dd className="narrow text-2xl font-extrabold sm:text-3xl">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function ClearScreen({ s, onNext, onReplay, onQuit, ...publish }: { s: Snapshot; onNext: () => void; onReplay: () => void; onQuit: () => void } & PublishProps) {
  const wrong = s.output.filter((o) => !o.ok).length;
  const isLive = s.mode === "live";
  const isTraining = s.mode === "training";
  const isQuantize = s.mode === "quantize";
  const nextLabel = "Next level";
  return (
    <Panel label="Run complete">
      <H2>{wrong === 0 ? "Sequence complete" : "Complete, with some invention"}</H2>
      {isLive ? (
        <p className="text-lg font-bold">Live level {s.levelIndex + 1}: {getLiveLevel(s.levelIndex).name}</p>
      ) : isTraining ? (
        <p className="text-lg font-bold">Training {s.levelIndex + 1}: {getTrainingLevel(s.levelIndex).name}</p>
      ) : isQuantize ? (
        <p className="text-lg font-bold">Quantize {s.levelIndex + 1}: {getQuantizeLevel(s.levelIndex).name}</p>
      ) : null}
      <div>
        <ContextLine s={s} className="text-xl leading-relaxed sm:text-2xl" />
        {wrong > 0 && <p className="mt-2 text-base">Black tokens were unlikely picks. The model has to carry on from them anyway.</p>}
      </div>
      <Stats
        rows={[
          ["Score", s.score.toLocaleString("en-US")],
          ["Right gates", `${s.choices.right} of ${s.choices.total}`],
          ["Bonus", `+${s.bonus.toLocaleString("en-US")}`],
        ]}
      />
      <MistakeReview s={s} />
      <CompletionRecap s={s} />
      <QuantArtifact s={s} />
      <PublishScore s={s} {...publish} />
      <div className="flex flex-wrap gap-3">
        <Primary onClick={onNext} wait={800}>{nextLabel}</Primary>
        <Secondary onClick={onReplay}>Replay</Secondary>
        <Secondary onClick={onQuit}>Main menu</Secondary>
      </div>
    </Panel>
  );
}

export function OverScreen({ s, best, isBest, onRetry, onReplay, onQuit, ...publish }: { s: Snapshot; best: number; isBest: boolean; onRetry: () => void; onReplay: () => void; onQuit: () => void } & PublishProps) {
  const label = "Retry";
  return (
    <Panel label="Run over">
      <H2>Coherence lost</H2>
      <ContextLine s={s} className="text-xl leading-relaxed sm:text-2xl" />
      <Stats
        rows={[
          ["Score", s.score.toLocaleString("en-US")],
          [isBest ? "New best" : "Best", best.toLocaleString("en-US")],
          ["Right gates", `${s.choices.right} of ${s.choices.total}`],
        ]}
      />
      <MistakeReview s={s} />
      <QuantArtifact s={s} />
      <p className="text-lg leading-snug">
        {s.mode === "live" ? `Retrying puts you back at the start of live level ${s.levelIndex + 1} with the score you had there, and a fresh seed.` : `Retrying puts you back at the start of level ${s.levelIndex + 1} with the score you had there.`}
      </p>
      <PublishScore s={s} {...publish} />
      <div className="flex flex-wrap gap-3">
        <Primary onClick={onRetry} wait={800}>{label}</Primary>
        <Secondary onClick={onReplay}>Replay</Secondary>
        <Secondary onClick={onQuit}>Main menu</Secondary>
      </div>
    </Panel>
  );
}
