import { useCallback, useEffect, useRef, useState } from "react";
import Hud from "./components/Hud";
import { ClearScreen, OverScreen, PauseScreen, TitleScreen } from "./components/Screens";
import { Engine, type Action, type Snapshot } from "./game/engine";
import { getLiveLevel, getQuantizeLevel, getTrainingLevel, type LiveStrategy } from "./game/liverun";
import { randomSeed, type LiveTopic } from "./game/livemodel";
import { cn } from "./utils/cn";
import { track } from "./utils/analytics";
import { loadBoard, recordRun, type RunEntry } from "./utils/leaderboard";
import {
  getPlayerName,
  loadMyRunIds,
  MAX_NAME_LENGTH,
  newRunId,
  publishScore as publishRemoteScore,
  rememberMyRun,
  setPlayerName,
  type PublishState,
  type RemoteEntry,
} from "./utils/remoteBoard";

const KEYS: Record<string, Action> = {
  ArrowLeft: "left",
  KeyA: "left",
  ArrowRight: "right",
  KeyD: "right",
  ArrowUp: "jump",
  KeyW: "jump",
  Space: "jump",
  ArrowDown: "duck",
  KeyS: "duck",
};

const SWIPE = 24;

function load(key: string) {
  try {
    return Number(localStorage.getItem(key)) || 0;
  } catch {
    return 0;
  }
}
function save(key: string, value: number) {
  try {
    localStorage.setItem(key, String(value));
  } catch {
    // Private browsing: progress lasts for this visit only.
  }
}
function loadText(key: string, fallback: string) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}
function saveText(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Private browsing: settings last for this visit only.
  }
}

export default function App() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const engine = useRef<Engine | null>(null);
  const levelStartScore = useRef(0);
  const swipe = useRef<{ id: number; x: number; y: number; used: boolean } | null>(null);
  const startedAt = useRef(0);
  const gatesSinceStart = useRef(0);
  /** Monotonic id per started run, so the leaderboard records each run once
   *  even though the clear/over effect re-fires on snapshot changes. */
  const runSeq = useRef(0);
  const boardRecordedFor = useRef(-1);

  const [s, setS] = useState<Snapshot | null>(null);
  const [failed, setFailed] = useState(false);
  const [muted, setMuted] = useState(() => load("nt-muted") === 1);
  const [touch, setTouch] = useState(() => window.matchMedia("(pointer: coarse)").matches);
  const [best, setBest] = useState(() => load("nt-best"));
  const [isBest, setIsBest] = useState(false);
  const [, setUnlocked] = useState(() => load("nt-unlocked"));
  const [liveUnlocked, setLiveUnlocked] = useState(() => load("nt-live-unlocked"));
  const [trainingUnlocked, setTrainingUnlocked] = useState(() => load("nt-training-unlocked"));
  const [quantizeUnlocked, setQuantizeUnlocked] = useState(() => load("nt-quantize-unlocked"));
  const [liveStrategy, setLiveStrategyState] = useState<LiveStrategy>(() => loadText("nt-live-strategy", "balanced") as LiveStrategy);
  const [liveTopic, setLiveTopicState] = useState<LiveTopic>(() => loadText("nt-live-topic", "story") as LiveTopic);
  const [board, setBoard] = useState<RunEntry[]>(() => loadBoard());
  // Shared (global) leaderboard state: the player's display name, which of
  // their runs are published (for row highlighting), and this run's
  // publish status on the end screens.
  const [playerName, setPlayerNameState] = useState(() => getPlayerName());
  const [myRunIds, setMyRunIds] = useState<string[]>(() => loadMyRunIds());
  const [publishState, setPublishState] = useState<PublishState>("idle");
  const [publishRank, setPublishRank] = useState<number | null>(null);
  /** The finished run awaiting publication, set once per run end. */
  const pendingPublish = useRef<RemoteEntry | null>(null);
  const publishInFlightFor = useRef<string | null>(null);

  useEffect(() => {
    let dead = false;
    let observer: ResizeObserver | undefined;
    // Labels are painted to textures, so the font has to be ready first.
    const fonts = Promise.all(
      ["800 condensed 40px", "800 expanded 40px", "800 40px"].map((f) => document.fonts.load(`${f} "Archivo Variable"`)),
    ).catch(() => undefined);
    void fonts.then(() => {
      if (dead || !canvas.current) return;
      try {
        engine.current = new Engine(canvas.current, setS);
      } catch {
        setFailed(true);
        return;
      }
      engine.current.sound.setMuted(load("nt-muted") === 1);
      observer = new ResizeObserver(() => engine.current?.resize());
      observer.observe(canvas.current);
    });
    track("page_view");
    return () => {
      dead = true;
      observer?.disconnect();
      engine.current?.dispose();
      engine.current = null;
    };
  }, []);

  const phase = s?.phase ?? "demo";
  const score = s?.score ?? 0;
  const levelIndex = s?.levelIndex ?? 0;
  const mode = s?.mode ?? "classic";

  /** Publish one finished run to the global board. In-flight duplicates for
   *  the same run are ignored; the server dedupes on runId as a backstop. */
  const doPublish = useCallback((entry: RemoteEntry) => {
    if (publishInFlightFor.current === entry.runId) return;
    publishInFlightFor.current = entry.runId;
    setPublishState("publishing");
    void publishRemoteScore(entry).then((result) => {
      publishInFlightFor.current = null;
      if (result.status === "published") {
        setPublishState("published");
        setPublishRank(result.rank);
        setMyRunIds(rememberMyRun(entry.runId));
        track("leaderboard_publish", { mode: entry.mode, levelIndex: entry.levelIndex, score: entry.score, rank: result.rank ?? 0, duplicate: result.duplicate });
      } else if (result.status === "unavailable") {
        setPublishState("unavailable");
        track("leaderboard_unavailable", { mode: entry.mode, levelIndex: entry.levelIndex });
      } else {
        setPublishState("error");
      }
    });
  }, []);

  useEffect(() => {
    if (phase !== "clear" && phase !== "over") return;
    let isBestNow = false;
    if (score > load("nt-best")) {
      save("nt-best", score);
      setBest(score);
      setIsBest(true);
      isBestNow = true;
    }
    if (phase === "clear" && mode === "classic" && levelIndex + 1 > load("nt-unlocked")) {
      save("nt-unlocked", levelIndex + 1);
      setUnlocked(levelIndex + 1);
    }
    if (phase === "clear" && mode === "live" && levelIndex + 1 > load("nt-live-unlocked")) {
      save("nt-live-unlocked", levelIndex + 1);
      setLiveUnlocked(levelIndex + 1);
    }
    if (phase === "clear" && mode === "training" && levelIndex + 1 > load("nt-training-unlocked")) {
      save("nt-training-unlocked", levelIndex + 1);
      setTrainingUnlocked(levelIndex + 1);
    }
    if (phase === "clear" && mode === "quantize" && levelIndex + 1 > load("nt-quantize-unlocked")) {
      save("nt-quantize-unlocked", levelIndex + 1);
      setQuantizeUnlocked(levelIndex + 1);
    }
    if (boardRecordedFor.current !== runSeq.current) {
      boardRecordedFor.current = runSeq.current;
      setBoard(
        recordRun({
          score,
          mode,
          levelIndex,
          right: s?.choices.right ?? 0,
          total: s?.choices.total ?? 0,
          date: Date.now(),
        }),
      );
      // Prepare this run for publication to the global board. If the player
      // already has a name, publish straight away; otherwise the end screen
      // offers the name + Publish controls.
      const entry: RemoteEntry = {
        name: getPlayerName(),
        score,
        mode,
        levelIndex,
        right: s?.choices.right ?? 0,
        total: s?.choices.total ?? 0,
        date: Date.now(),
        runId: newRunId(),
      };
      pendingPublish.current = entry;
      setPublishState("idle");
      setPublishRank(null);
      if (entry.name.trim().length >= 2) doPublish(entry);
    }
    const duration = Math.max(1, Math.round((performance.now() - startedAt.current) / 1000));
    track(phase === "clear" ? "run_complete" : "run_over", {
      mode,
      levelIndex,
      score,
      duration,
      gates: gatesSinceStart.current,
      right: s?.choices.right ?? 0,
      total: s?.choices.total ?? 0,
      isBest: isBestNow,
      passes: s?.passes ?? 0,
      tokens: s?.output?.length ?? 0,
      liveMs: s?.liveMs ?? 0,
    });
  }, [phase, score, levelIndex, mode, s]);

  const startClassic = useCallback((l: number) => {
    setIsBest(false);
    runSeq.current++;
    startedAt.current = performance.now();
    gatesSinceStart.current = 0;
    levelStartScore.current = 0;
    track("run_start", { mode: "classic", levelIndex: l });
    engine.current?.start(l, 0);
  }, []);

  /** Start a live stage. `carryScore` is the score at the start of the stage
   *  (carried over from the previous live level, or the retry baseline). */
  const startLive = useCallback(
    (l: number, carryScore = 0) => {
      setIsBest(false);
      runSeq.current++;
      startedAt.current = performance.now();
      gatesSinceStart.current = 0;
      levelStartScore.current = carryScore;
      track("run_start", { mode: "live", levelIndex: l });
      const seed = randomSeed(Math.random, liveTopic);
      engine.current?.startLive(seed, carryScore, getLiveLevel(l).passes, l, liveStrategy, liveTopic);
    },
    [liveStrategy, liveTopic],
  );

  const onLiveStrategy = useCallback((st: LiveStrategy) => {
    saveText("nt-live-strategy", st);
    setLiveStrategyState(st);
  }, []);
  const onLiveTopic = useCallback((tp: LiveTopic) => {
    saveText("nt-live-topic", tp);
    setLiveTopicState(tp);
  }, []);

  /** Start a training stage (learning loop path). */
  const startTraining = useCallback(
    (l: number, carryScore = 0) => {
      setIsBest(false);
      runSeq.current++;
      startedAt.current = performance.now();
      gatesSinceStart.current = 0;
      levelStartScore.current = carryScore;
      track("run_start", { mode: "training", levelIndex: l });
      const seed = randomSeed(Math.random, "story");
      engine.current?.startTraining(seed, carryScore, getTrainingLevel(l).passes, l, liveStrategy);
    },
    [liveStrategy],
  );

  /** Start a quantization stage (compression path, model-topic seeds). */
  const startQuantize = useCallback(
    (l: number, carryScore = 0) => {
      setIsBest(false);
      runSeq.current++;
      startedAt.current = performance.now();
      gatesSinceStart.current = 0;
      levelStartScore.current = carryScore;
      track("run_start", { mode: "quantize", levelIndex: l });
      const seed = randomSeed(Math.random, "model");
      engine.current?.startQuantize(seed, carryScore, getQuantizeLevel(l).passes, l, liveStrategy);
    },
    [liveStrategy],
  );

  /** Save the player's leaderboard name (kept raw in state while typing,
   *  trimmed in storage). */
  const onPlayerName = useCallback((name: string) => {
    setPlayerNameState(name.slice(0, MAX_NAME_LENGTH));
    setPlayerName(name);
  }, []);

  /** Publish the just-finished run under the given name (end-screen button). */
  const onPublish = useCallback(
    (name: string) => {
      const entry = pendingPublish.current;
      const clean = name.trim().slice(0, MAX_NAME_LENGTH);
      if (!entry || clean.length < 2) return;
      setPlayerName(clean);
      setPlayerNameState(clean);
      doPublish({ ...entry, name: clean });
    },
    [doPublish],
  );

  /** Replay the just-finished run under the hood (same recording). */
  const startReplay = useCallback(() => {
    const rec = s?.recording;
    if (!rec) return;
    track("replay_open", { mode: rec.mode, levelIndex: rec.levelIndex, passes: rec.passes });
    engine.current?.startReplay(rec);
  }, [s]);

  const toggleMute = useCallback(() => {
    setMuted((m) => {
      save("nt-muted", m ? 0 : 1);
      engine.current?.sound.setMuted(!m);
      return !m;
    });
  }, []);
  const quit = useCallback(() => {
    track("return_menu", { mode, levelIndex });
    engine.current?.demo();
  }, [mode, levelIndex]);

  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.code === "KeyM" && !e.repeat) return toggleMute();
      if ((e.code === "KeyP" || e.code === "Escape") && !e.repeat) {
        if (phase === "play") engine.current?.pause();
        else if (phase === "pause") engine.current?.resume();
        return;
      }
      const a = KEYS[e.code];
      if (!a || phase !== "play") return;
      e.preventDefault();
      setTouch(false);
      if (!e.repeat) engine.current?.input(a);
    };
    const away = () => {
      if (document.hidden) engine.current?.pause();
    };
    const blur = () => engine.current?.pause();
    window.addEventListener("keydown", down);
    window.addEventListener("blur", blur);
    document.addEventListener("visibilitychange", away);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("blur", blur);
      document.removeEventListener("visibilitychange", away);
    };
  }, [phase, toggleMute]);

  // Count gate resolutions for analytics.
  useEffect(() => {
    if (!s) return;
    if (s.choices.total > gatesSinceStart.current) {
      const delta = s.choices.total - gatesSinceStart.current;
      gatesSinceStart.current = s.choices.total;
      if (delta > 0) track("gate_resolved", { mode, levelIndex, stage: s.stage, right: s.choices.right, total: s.choices.total, liveMs: s.liveMs });
    }
  }, [s, mode]);

  const onDown = (e: React.PointerEvent) => {
    if (e.pointerType !== "mouse") setTouch(true);
    swipe.current = { id: e.pointerId, x: e.clientX, y: e.clientY, used: false };
  };
  const onMove = (e: React.PointerEvent) => {
    const w = swipe.current;
    if (!w || w.id !== e.pointerId) return;
    const dx = e.clientX - w.x;
    const dy = e.clientY - w.y;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < (w.used ? SWIPE * 2.6 : SWIPE)) return;
    engine.current?.input(Math.abs(dx) > Math.abs(dy) ? (dx < 0 ? "left" : "right") : dy < 0 ? "jump" : "duck");
    swipe.current = { id: w.id, x: e.clientX, y: e.clientY, used: true };
  };
  const onUp = (e: React.PointerEvent) => {
    const w = swipe.current;
    swipe.current = null;
    if (!w || w.used || w.id !== e.pointerId || e.type === "pointercancel") return;
    engine.current?.input(e.clientX < window.innerWidth / 2 ? "left" : "right");
  };

  if (failed) {
    return (
      <div className="grid h-full place-items-center p-6">
        <p className="max-w-md text-xl font-bold">This game needs WebGL, and your browser has it turned off. Turn on hardware acceleration, then reload the page.</p>
      </div>
    );
  }

  const title = phase === "demo";
  return (
    <div className="fixed inset-0 overflow-hidden">
      <div
        className={cn("absolute touch-none", title ? "inset-x-0 top-0 h-[34%] landscape:inset-y-0 landscape:right-0 landscape:left-[min(27rem,48vw)] landscape:h-full" : "inset-0")}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
      >
        <canvas ref={canvas} className="absolute inset-0 size-full" aria-label="Game view" />
      </div>

      {title && (
        <TitleScreen
          best={best}
          liveUnlocked={liveUnlocked}
          board={board}
          playerName={playerName}
          onPlayerName={onPlayerName}
          myRunIds={myRunIds}
          touch={touch}
          onLive={(l) => startLive(l)}
          trainingUnlocked={trainingUnlocked}
          quantizeUnlocked={quantizeUnlocked}
          liveStrategy={liveStrategy}
          onLiveStrategy={onLiveStrategy}
          liveTopic={liveTopic}
          onLiveTopic={onLiveTopic}
          onTraining={(l) => startTraining(l)}
          onQuantize={(l) => startQuantize(l)}
        />
      )}
      {s && (phase === "play" || phase === "replay") && <Hud s={s} touch={touch} muted={muted} onMute={toggleMute} onPause={() => engine.current?.pause()} />}
      {s && phase === "replay" && (
        <button
          type="button"
          onClick={() => engine.current?.demo()}
          className="absolute right-4 bottom-4 z-10 min-h-11 rounded-xl border-2 border-ink bg-white px-5 text-lg font-bold hover:bg-ink hover:text-white active:translate-y-px"
        >
          Exit replay
        </button>
      )}
      {s && phase === "pause" && (
        <PauseScreen
          s={s}
          touch={touch}
          onResume={() => engine.current?.resume()}
          onRestart={() =>
            s.mode === "live"
              ? startLive(levelIndex, levelStartScore.current)
              : s.mode === "training"
                ? startTraining(levelIndex, levelStartScore.current)
                : s.mode === "quantize"
                  ? startQuantize(levelIndex, levelStartScore.current)
                  : startClassic(levelIndex)
          }
          onQuit={quit}
        />
      )}
      {s && phase === "clear" && (
        <ClearScreen
          s={s}
          onNext={() =>
            s.mode === "live"
              ? startLive(levelIndex + 1, score)
              : s.mode === "training"
                ? startTraining(levelIndex + 1, score)
                : s.mode === "quantize"
                  ? startQuantize(levelIndex + 1, score)
                  : startClassic(levelIndex + 1)
          }
          onReplay={startReplay}
          onQuit={quit}
          playerName={playerName}
          onPlayerName={onPlayerName}
          onPublish={onPublish}
          publishState={publishState}
          publishRank={publishRank}
        />
      )}
      {s && phase === "over" && (
        <OverScreen
          s={s}
          best={best}
          isBest={isBest}
          onRetry={() =>
            s.mode === "live"
              ? startLive(levelIndex, levelStartScore.current)
              : s.mode === "training"
                ? startTraining(levelIndex, levelStartScore.current)
                : s.mode === "quantize"
                  ? startQuantize(levelIndex, levelStartScore.current)
                  : startClassic(levelIndex)
          }
          onReplay={startReplay}
          onQuit={quit}
          playerName={playerName}
          onPlayerName={onPlayerName}
          onPublish={onPublish}
          publishState={publishState}
          publishRank={publishRank}
        />
      )}
    </div>
  );
}
