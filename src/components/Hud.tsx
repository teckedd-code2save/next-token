import type { ReactNode } from "react";
import { MAX_HEALTH, type Snapshot } from "../game/engine";
import { STAGES } from "../game/palette";

const TRAINING_STAGE_LABELS: Record<(typeof STAGES)[number]["id"], string> = {
  tokenize: "Tokenize",
  embed: "Embed",
  attend: "Attention",
  transform: "FFN",
  sample: "Loss",
  loop: "Update",
};

const QUANTIZE_STAGE_LABELS: Record<(typeof STAGES)[number]["id"], string> = {
  tokenize: "Weights",
  embed: "Round",
  attend: "Clip",
  transform: "INT",
  sample: "Check",
  loop: "Ship",
};
import { cn } from "../utils/cn";

/** The growing input: prompt pieces first, then everything the model has produced. */
export function ContextLine({ s, className }: { s: Pick<Snapshot, "tokens" | "tokenized" | "output">; className?: string }) {
  const rest = s.tokens.slice(s.tokenized).join("");
  return (
    <p className={cn("whitespace-pre-wrap break-words", className)}>
      {s.tokens.slice(0, s.tokenized).map((t, i) => (
        <span key={i} className={cn("rounded-[3px] py-px", i % 2 ? "bg-ink/15" : "bg-sun/70")}>
          {t}
        </span>
      ))}
      <span className="text-ink/65">{rest}</span>
      {s.output.map((o, i) => (
        <span key={`o${i}`} className={cn("ml-0.5 rounded-[3px] px-1 py-px font-bold", o.ok ? "bg-pink" : "bg-ink text-white")}>
          {o.text}
        </span>
      ))}
    </p>
  );
}

function IconButton({ label, onClick, children }: { label: string; onClick: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onClick={(e) => {
        e.currentTarget.blur();
        onClick();
      }}
      className="pointer-events-auto grid size-11 place-items-center rounded-lg bg-white text-ink hover:bg-ink hover:text-white"
    >
      <svg viewBox="0 0 24 24" className="size-5" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
        {children}
      </svg>
    </button>
  );
}

const HINTS = {
  lane: { key: "← or → to change lane", touch: "Swipe left or right" },
  jump: { key: "↑ or Space to jump", touch: "Swipe up to jump" },
  duck: { key: "↓ to duck", touch: "Swipe down to duck" },
};

interface Props {
  s: Snapshot;
  touch: boolean;
  muted: boolean;
  onMute: () => void;
  onPause: () => void;
}

export default function Hud({ s, touch, muted, onMute, onPause }: Props) {
  return (
    <div className="pointer-events-none absolute inset-0 flex flex-col p-3 pt-[max(0.75rem,env(safe-area-inset-top))] pb-[max(0.75rem,env(safe-area-inset-bottom))] select-none sm:p-5 short:p-3!">
      <div className="flex items-start justify-between gap-4">
        <div className="flex flex-col gap-1">
          <div className="flex h-5 items-center gap-2 text-sm leading-none font-semibold">
            Score
            {s.mode === "live" && (
              <span className="rounded bg-pink px-1.5 py-0.5 text-[10px] leading-none font-extrabold tracking-widest text-white">LIVE</span>
            )}
            {s.mult > 1 && (
              <span key={s.mult} className="bump rounded-[4px] bg-ink px-1.5 py-1 text-sm leading-none font-extrabold text-white">
                ×{s.mult}
              </span>
            )}
          </div>
          <div className="wide text-2xl leading-none font-extrabold sm:text-5xl short:text-2xl!">{s.score.toLocaleString("en-US")}</div>
        </div>
        <div className="flex items-start gap-2 sm:gap-3">
          <div className="mr-1 text-right">
            <div className="text-sm leading-none font-semibold">Coherence</div>
            <div className="mt-1.5 flex justify-end gap-1" role="img" aria-label={`${s.health} of ${MAX_HEALTH} coherence left`}>
              {Array.from({ length: MAX_HEALTH }, (_, i) => (
                <span key={i} className={cn("h-5 w-3.5 rounded-[4px] border-2 border-ink sm:h-6 sm:w-5", i < s.health && "bg-ink")} />
              ))}
            </div>
          </div>
          <IconButton label={muted ? "Turn sound on" : "Turn sound off"} onClick={onMute}>
            <path d="M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z" />
            {muted ? <path d="m16 9.5 5 5m0-5-5 5" /> : <path d="M15.5 9a4 4 0 0 1 0 6M18 6.5a8 8 0 0 1 0 11" />}
          </IconButton>
          <IconButton label="Pause" onClick={onPause}>
            <path d="M8.5 6v12M15.5 6v12" strokeWidth="3.4" />
          </IconButton>
        </div>
      </div>

      <div className="mx-auto mt-3 w-full max-w-xl landscape:-mt-12 landscape:max-w-[min(30rem,40vw)] xl:landscape:-mt-[4.6rem] short:-mt-11!">
        <div className="rounded-xl bg-white px-4 py-3 text-center short:px-3 short:py-1.5">
          <ContextLine s={s} className="text-sm leading-relaxed sm:text-base short:text-xs!" />
          <div className="mt-1 text-xl leading-tight font-extrabold text-balance sm:text-2xl short:mt-0 short:text-base!">{s.ask}</div>
          {s.liveInfo && <div className="mt-0.5 text-xs font-semibold text-ink/55">{s.liveInfo}</div>}
          {s.cache > 0 && <div className="mt-0.5 text-xs font-extrabold text-ink/70">KV cache ×{s.cache}</div>}
          {s.mode === "training" && (
            <div className="mx-auto mt-2 flex max-w-72 items-center gap-2">
              <span className="text-xs font-extrabold whitespace-nowrap">Loss {s.loss.toFixed(2)}</span>
              <div className="h-2.5 flex-1 overflow-hidden rounded-[2px] bg-ink/15">
                <div className="h-full bg-ink transition-all duration-300" style={{ width: `${Math.max(4, Math.min(100, (s.loss / 2.5) * 100))}%` }} />
              </div>
            </div>
          )}
          {s.mode === "quantize" && (
            <div className="mx-auto mt-2 flex max-w-72 items-center gap-2">
              <span className="text-xs font-extrabold whitespace-nowrap">Err {s.qerror.toFixed(3)}</span>
              <div className="h-2.5 flex-1 overflow-hidden rounded-[2px] bg-ink/15">
                <div className="h-full bg-ink transition-all duration-300" style={{ width: `${Math.max(4, Math.min(100, (s.qerror / 0.12) * 100))}%` }} />
              </div>
            </div>
          )}
          {s.replayInfo && <div className="mt-0.5 text-xs font-extrabold tracking-wide text-ink/70">{s.replayInfo}</div>}
          {s.dims && (
            <div className="mx-auto mt-2 flex max-w-72 gap-0.5 short:mt-1" role="img" aria-label={`${s.dims.got} of ${s.dims.total} vector values collected`}>
              {Array.from({ length: s.dims.total }, (_, i) => (
                <span key={i} className={cn("h-2.5 flex-1 rounded-[2px]", i < s.dims!.got ? "bg-ink" : "bg-ink/15")} />
              ))}
            </div>
          )}
        </div>

        {s.gate && (
          <div className="mt-2 grid grid-cols-3 gap-2 landscape:hidden">
            {s.gate.labels.map((label, i) => (
              <div
                key={`${s.gate!.id}-${i}`}
                className={cn(
                  "narrow flex min-h-12 flex-col items-center justify-center rounded-lg px-1 text-xl leading-tight font-extrabold",
                  s.lane === i ? "bg-ink text-white" : "bg-white",
                )}
              >
                {label}
                {s.gate!.pct && <span className="text-sm font-semibold">{s.gate!.pct[i]}%</span>}
              </div>
            ))}
          </div>
        )}

        <div className="mt-2 flex flex-col items-center gap-2" aria-live="polite">
          {s.toast && (
            <div key={s.toast.id} className={cn("drop rounded-lg px-4 py-2 text-center text-base font-bold", s.toast.bad ? "bg-ink text-white" : "bg-white")}>
              {s.toast.text}
            </div>
          )}
        </div>
      </div>

      <div className="mt-auto flex flex-col items-center gap-3">
        {s.hint && (
          <div key={s.hint} className="drop rounded-xl bg-white px-5 py-3 text-xl font-extrabold sm:text-2xl">
            {touch ? HINTS[s.hint].touch : HINTS[s.hint].key}
          </div>
        )}
        {s.mode === "training" && (
          <div className="rounded-xl bg-white px-3 py-1 text-xs font-extrabold tracking-wide sm:text-sm">Emb → Attn → FFN → Head → Loss → ∇ → Update</div>
        )}
        {s.mode === "quantize" && (
          <div className="rounded-xl bg-white px-3 py-1 text-xs font-extrabold tracking-wide sm:text-sm">FP32 → Round → Clip → INT → Check → Ship</div>
        )}
        <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-1 rounded-xl bg-white p-1.5 sm:pr-4 short:hidden">
          <ol className="flex items-center gap-0.5 text-[13px] font-bold sm:gap-1 sm:text-base">
            {STAGES.map((st) => (
              <li
                key={st.id}
                aria-current={st.id === s.stage ? "step" : undefined}
                className={cn("narrow rounded-md px-1.5 py-1 leading-none sm:px-2.5 sm:py-1.5", st.id === s.stage && "bg-ink text-white")}
              >
                {s.mode === "training" ? TRAINING_STAGE_LABELS[st.id] : s.mode === "quantize" ? QUANTIZE_STAGE_LABELS[st.id] : st.label}
              </li>
            ))}
          </ol>
          <div className="text-[13px] font-bold sm:text-base">
            {s.mode === "live" ? (
              <>Live level {s.levelIndex + 1}, token {s.pass + 1} of {s.passes}</>
            ) : s.mode === "training" ? (
              <>Training {s.levelIndex + 1} · epoch {s.pass + 1}/{s.passes} · loss {s.loss.toFixed(2)}</>
            ) : s.mode === "quantize" ? (
              <>Quantize {s.levelIndex + 1} · chunk {s.pass + 1}/{s.passes} · err {s.qerror.toFixed(3)}</>
            ) : (
              <>Level {s.levelIndex + 1}, token {s.pass + 1} of {s.passes}</>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
