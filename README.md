# Next Token

A 3D browser game where you play a piece of text running through a language
model — tokenization, embedding, attention, transformer layers and
autoregressive sampling — and the tokens you pick steer what gets written.

Two modes:

- **Classic** — hand-designed levels that each teach one piece of how
  inference works, with lessons on the results screen.
- **Live** — real autoregressive next-token prediction. Gates are produced
  from a tiny n-gram language model baked into the browser. If the server has
  an `OPENAI_API_KEY` set, `api/next` calls the OpenAI chat completions
  endpoint with `logprobs` and surfaces the top three candidates; otherwise
  it falls back to the local model. The same game loop, scoring and movement
  run unchanged.

Built with React, Vite, Tailwind CSS and three.js. All audio and art is
synthesized in code — no external assets.

## Run it locally

```bash
npm install
npm run dev       # start a dev server
npm run build     # build a static site into dist/
npm run preview   # preview the production build
node api/next.mjs # only needed if you want to run the API locally
```

The build produces `dist/index.html` with everything inlined, and copies
`api/` into `dist/api/` so that a single `vercel deploy` serves both the
game and the `/api/next` endpoint.

## Controls

- Keyboard: arrow keys or WASD to move, Space/↑ to jump, ↓/S to duck, P to pause, M to mute.
- Touch: swipe left/right/up/down, or tap a side to change lane.

## Serverless inference (optional)

The file `api/next.mjs` is a Vercel Node function. It takes a JSON body of
`{ context: string[] }` (the tokens written so far, each with any leading
whitespace intact) and returns:

```json
{
  "candidates": [{ "token": " the", "p": 0.42 }, { "token": " a", "p": 0.21 }, { "token": " one", "p": 0.12 }],
  "latencyMs": 42,
  "source": "openai"
}
```

Set the following environment variables in the Vercel project dashboard to
use a hosted model:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | (unset) | Bearer token. When unset, the endpoint runs the baked-in model. |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible chat-completions endpoint. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name. Must support `logprobs` + `top_logprobs: 3`. |

The endpoint has a 7 second timeout, aborts duplicate in-flight work and
falls back to the local model on any failure. Keys never ship to the client.

## Deploy

A `vercel.json` is already provided that builds `dist/` and copies the
API. Push the repo to GitHub and import it at <https://vercel.com/new>, or
run `npx vercel --prod` locally.

Vercel Analytics is enabled for page views plus custom events:
`run_start`, `gate_resolved`, `run_complete`, `run_over`, `return_menu`.
Events include the mode, level, score and a per-session id stored in
`sessionStorage`.
