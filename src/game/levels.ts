export type Stage = "tokenize" | "embed" | "attend" | "transform" | "sample" | "loop";

export interface AttnQuestion {
  /** The question shown to the player: what is this query looking for? */
  ask: string;
  /** The key token with the highest attention weight. */
  key: string;
  /** Two other keys from the context. */
  others: [string, string];
}

export interface OutputToken {
  text: string;
  /** Lower-probability candidates. */
  others: [string, string];
}

export interface Level {
  name: string;
  /** Exact token pieces. A leading space belongs to the token, as in real BPE vocabularies. */
  tokens: string[];
  /** One entry per forward pass. The first pass (prefill) has two, one per layer. */
  attention: AttnQuestion[][];
  output: OutputToken[];
  lesson: string;
}

export const LEVELS: Level[] = [
  {
    name: "First forward pass",
    tokens: ["The", " cat", " sat", " on", " the"],
    attention: [
      [
        { ask: "Who sat?", key: "cat", others: ["on", "The"] },
        { ask: "What did the cat do?", key: "sat", others: ["the", "on"] },
      ],
      [{ ask: "Who likes it warm?", key: "cat", others: ["on", "the"] }],
    ],
    output: [
      { text: " warm", others: [" loud", " taxed"] },
      { text: " mat", others: [" moon", " law"] },
    ],
    lesson:
      "A language model writes one token at a time. Each pass through the network produces a single token, and that token joins the input for the next pass.",
  },
  {
    name: "Subword pieces",
    tokens: ["Pen", "guins", " can", "'t", " fly", " but", " they"],
    attention: [
      [
        { ask: "Who are “they”?", key: "guins", others: ["but", "can"] },
        { ask: "What can't they do?", key: "fly", others: ["but", "they"] },
      ],
      [{ ask: "Which word flips the meaning?", key: "but", others: ["fly", "they"] }],
      [{ ask: "What are they good at?", key: "swim", others: ["fly", "but"] }],
    ],
    output: [
      { text: " swim", others: [" sing", " sink"] },
      { text: " very", others: [" sofa", " blue"] },
      { text: " well", others: [" wall", " late"] },
    ],
    lesson:
      "“Penguins” isn't one token. Rare words get split into common pieces, so a vocabulary of around 100,000 pieces can spell anything.",
  },
  {
    name: "What is “it”?",
    tokens: ["Our", " tro", "phy", " won't", " fit", ", it", " is", " too"],
    attention: [
      [
        { ask: "What is “it”?", key: "phy", others: ["fit", "Our"] },
        { ask: "Too … to do what?", key: "fit", others: ["Our", "is"] },
      ],
      [{ ask: "Which word says it failed?", key: "won't", others: ["is", "Our"] }],
      [{ ask: "Which word gives its size?", key: "tall", others: ["is", "Our"] }],
      [{ ask: "What needs a place to go?", key: "phy", others: ["for", "too"] }],
    ],
    output: [
      { text: " tall", others: [" shy", " wet"] },
      { text: " for", others: [" fur", " if"] },
      { text: " the", others: [" they", " an"] },
      { text: " shelf", others: [" shell", " self"] },
    ],
    lesson:
      "Attention lets “it” look back at every earlier token and pull meaning from the right one. Without it, “it” is just two letters.",
  },
  {
    name: "Closing brackets",
    tokens: ["for", " i", " in", " range", "(3)", ":", " print"],
    attention: [
      [
        { ask: "How many loops?", key: "(3)", others: ["for", "in"] },
        { ask: "What is the loop variable?", key: "i", others: ["range", "print"] },
      ],
      [{ ask: "What was just called?", key: "print", others: ["range", "in"] }],
      [{ ask: "What still needs closing?", key: "(", others: ["(3)", ":"] }],
    ],
    output: [
      { text: "(", others: ["[", "{"] },
      { text: "i", others: ["in", "j"] },
      { text: ")", others: ["]", "("] },
    ],
    lesson:
      "Code is only more text to a language model. It closes the bracket because attention still sees the one that was opened.",
  },
  {
    name: "Good night in French",
    tokens: ["Good", " night", " in", " French", " is", " “", "bon", "ne"],
    attention: [
      [
        { ask: "Which language?", key: "French", others: ["in", "is"] },
        { ask: "Which part of the day?", key: "night", others: ["Good", "is"] },
      ],
      [{ ask: "What was translated?", key: "night", others: ["French", "is"] }],
      [{ ask: "Which quote is still open?", key: "“", others: ["is", "in"] }],
    ],
    output: [
      { text: " nuit", others: [" jour", " nut"] },
      { text: "”", others: ["“", "‘"] },
      { text: ".", others: [",", "?"] },
    ],
    lesson:
      "“Jour” usually follows “bon”, but the token “night” outweighs it. Context shifts the probabilities away from the common answer.",
  },
  {
    name: "Tempting wrong answer",
    tokens: ["The", " cap", "ital", " of", " Austr", "alia", " is"],
    attention: [
      [
        { ask: "Which country?", key: "alia", others: ["ital", "of"] },
        { ask: "What kind of city?", key: "ital", others: ["is", "alia"] },
      ],
      [{ ask: "Where is this city?", key: "alia", others: ["is", "of"] }],
      [{ ask: "What was just answered?", key: "berra", others: ["ital", "alia"] }],
      [{ ask: "Which word rules it out?", key: "not", others: ["is", "of"] }],
    ],
    output: [
      { text: " Can", others: [" Syd", " Mel"] },
      { text: "berra", others: ["ada", "yon"] },
      { text: ", not", others: [", now", ", and"] },
      { text: " Sydney", others: [" sidney", " Sweden"] },
    ],
    lesson:
      "Sydney appears in text far more often than Canberra. A model that leans on frequency will say it with confidence, and that is a hallucination.",
  },
  {
    name: "Feeding yourself",
    tokens: ["Every", " tok", "en", " I", " wr", "ite", " be", "comes"],
    attention: [
      [
        { ask: "What gets written?", key: "en", others: ["I", "be"] },
        { ask: "Who writes?", key: "I", others: ["be", "Every"] },
      ],
      [{ ask: "What becomes a part?", key: "en", others: ["ite", "I"] }],
      [{ ask: "What comes before “of”?", key: "part", others: ["I", "Every"] }],
      [{ ask: "Who is “my”?", key: "I", others: ["of", "part"] }],
      [{ ask: "Which word looks ahead?", key: "next", others: ["my", "of"] }],
    ],
    output: [
      { text: " part", others: [" port", " past"] },
      { text: " of", others: [" off", " or"] },
      { text: " my", others: [" by", " me"] },
      { text: " next", others: [" nest", " text"] },
      { text: " input", others: [" output", " insect"] },
    ],
    lesson:
      "That sentence describes the whole trick. Predict one token, append it, run again. This loop is called autoregression.",
  },
];

export interface Difficulty {
  speed: number;
  /** Seconds between tokenizer gates. */
  gate: number;
  /** Seconds of reading time before an attention gate. */
  read: number;
  /** Seconds between obstacle rows. */
  row: number;
  rows: number;
  /** Chance that an obstacle sits between tokenizer gates. */
  clutter: number;
  /** Probability of the best candidate at sampling. */
  topP: number;
  /** How much the probability bars wobble. */
  temperature: number;
  /** 1 = beams show the true weights, 0 = beams are equal. */
  hint: number;
  /** Tokenizer decoys are misspelled versions of the answer. */
  trickyTokens: number;
  movers: number;
}

const TABLE: Difficulty[] = [
  { speed: 15, gate: 2.3, read: 3.6, row: 1.25, rows: 5, clutter: 0, topP: 0.74, temperature: 0, hint: 1, trickyTokens: 0, movers: 0 },
  { speed: 17, gate: 2.1, read: 3.3, row: 1.12, rows: 6, clutter: 0.35, topP: 0.66, temperature: 0.1, hint: 0.8, trickyTokens: 0.25, movers: 0 },
  { speed: 18.5, gate: 2.0, read: 3.1, row: 1.02, rows: 7, clutter: 0.5, topP: 0.58, temperature: 0.3, hint: 0.5, trickyTokens: 0.45, movers: 0.12 },
  { speed: 20.5, gate: 1.85, read: 2.9, row: 0.95, rows: 8, clutter: 0.6, topP: 0.52, temperature: 0.45, hint: 0.25, trickyTokens: 0.6, movers: 0.2 },
  { speed: 22, gate: 1.75, read: 2.75, row: 0.88, rows: 9, clutter: 0.7, topP: 0.48, temperature: 0.6, hint: 0, trickyTokens: 0.75, movers: 0.26 },
  { speed: 23.5, gate: 1.65, read: 2.6, row: 0.82, rows: 10, clutter: 0.8, topP: 0.45, temperature: 0.75, hint: 0, trickyTokens: 0.9, movers: 0.32 },
  { speed: 25, gate: 1.6, read: 2.5, row: 0.78, rows: 11, clutter: 0.9, topP: 0.42, temperature: 0.9, hint: 0, trickyTokens: 1, movers: 0.38 },
];

/** After the seven written levels, the prompts repeat at rising speed. */
export function getLevel(index: number): { level: Level; diff: Difficulty } {
  if (index < LEVELS.length) return { level: LEVELS[index], diff: TABLE[index] };
  const extra = index - LEVELS.length + 1;
  const last = TABLE[TABLE.length - 1];
  return {
    level: LEVELS[(index * 3 + 1) % LEVELS.length],
    diff: {
      ...last,
      speed: Math.min(33, last.speed + extra * 1.1),
      row: Math.max(0.66, last.row - extra * 0.015),
      gate: Math.max(1.3, last.gate - extra * 0.04),
      read: Math.max(2.1, last.read - extra * 0.05),
      movers: Math.min(0.6, last.movers + extra * 0.03),
    },
  };
}

/** Text as painted on a block: no leading space, no joining punctuation. */
export const show = (t: string) => t.trim().replace(/^, /, "");
