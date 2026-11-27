# zeroVague

**A context-aware ambiguity firewall for LLMs.**  
zeroVague intercepts vague prompts *before* generation, highlights the exact
words that caused the ambiguity, and resolves them with one click — or
automatically, from learned user habits.

> Problem #6: LLMs silently guess when a prompt is ambiguous, wasting compute and
> producing confident hallucinations. zeroVague turns that hidden guess into a
> visible, reversible, one-click decision.

---

## What it does

```
User prompt
   │
   ▼
┌─────────────────────────────┐
│ 1. Ambiguity firewall       │  local rule gate → optional LLM detector
│    (strict JSON contract)   │  {"is_ambiguous", "confusing_words",
└─────────────┬───────────────┘   "options", "assumed_preference"}
              │
      ┌───────┴────────┐
      │                │
   clear            ambiguous
      │                │
      │        ┌───────┴─────────────────────────────┐
      │        │ habit match?                        │
      │        │  yes → answer + visible "Assumed"   │
      │        │  no  → heatmap + 1-click choices    │
      │        └───────┬─────────────────────────────┘
      │                │
      └────────┬───────┘
               ▼
   Rewritten intent → main LLM → answer
```

* **Ambiguity heatmap** — ambiguous words are highlighted in amber inside the
  original prompt.
* **One-click interception** — 2–3 concrete interpretations, plus
  *“Let me type what I meant.”* Nothing is executed until the user decides.
* **Smart defaulting** — after repeated choices, the next identical ambiguity is
  auto-resolved, with a visible `st.info` banner and a **Change** button.
* **Developer dashboard** — estimated API tokens and compute time saved, live API
  usage, and the formula behind every number.
* **Demo presets** — Campus (*“I want to change my section.”*) and Supply chain
  (*“Allocate the remaining stock.”*).

---

## Quickstart

```bash
cd zeroVague

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

No API key is required: the app runs a deterministic local demo engine so the
entire interception flow works offline. To use a real model, paste a key into
**API Key (Live Mode)** in the sidebar (kept in memory only) or create `.env`:

```bash
cp .env.example .env
# then edit .env
```

Tested with Streamlit 1.67 and OpenAI SDK 3.60 on Python 3.13.

---

## 90-second judge demo

1. **Campus preset** (sidebar) → the prompt is intercepted, `section` is
   highlighted, and two meanings appear: *theory* vs *lab*.
2. Click **Change my lab section** → a “Rewritten intent” card appears, then a
   lab-specific checklist. The dashboard gains **800 tokens / 8.5 s saved**.
3. **Run the preset twice more**, always choosing the same meaning. On the third
   run, zeroVague **auto-resolves** from habit memory and shows
   *“Assumed Change my lab section… based on your history.”*
4. Click **Change** → the choices come back instantly (and the auto-resolution is
   removed from the dashboard, because the assumption was wrong).
5. **Supply chain preset** → *remaining* / *stock* are highlighted. Click
   **Let me type what I meant**, type an allocation rule, and submit — custom
   clarifications work too.
6. Open **`user_prefs.json`** and show that the habit was persisted per user.
7. Run `python evaluate.py` to show the detection benchmark.

Preset buttons are disabled while an interception is pending, so the demo cannot
get into an inconsistent state. Typing a fresh chat message discards the pending
prompt safely.

---

## Files

| File | Responsibility |
|---|---|
| `engine.py` | Detector (LLM + deterministic fallback), strict JSON parsing, habit memory, answer generation, token math |
| `app.py` | Streamlit chat UI, heatmap, interception card, smart defaults, dashboard, presets |
| `evaluate.py` | 20-prompt benchmark: precision/recall, False Interception Rate, token multiplier |
| `requirements.txt` | `streamlit`, `openai`, `python-dotenv` |
| `.streamlit/config.toml` | ChatGPT-style dark theme: neutral grays, white primary, 10px radii |
| `user_prefs.json` | Created at runtime; per-user habit history |
| `.env.example` | Optional provider configuration |

### Strict JSON contract

`detect_ambiguity()` always returns:

```json
{
  "is_ambiguous": true,
  "confusing_words": ["section"],
  "options": [
    "Change my theory section (lecture / classroom section)",
    "Change my lab section (practical / laboratory batch)"
  ],
  "assumed_preference": null
}
```

JSON mode is requested from the provider, then the response is extracted,
repaired (fences, trailing commas, smart quotes) and **validated**:
options are de-duplicated, limited to 3, and ambiguity is downgraded if fewer
than 2 usable options survive. Any provider failure falls back to the local rule
engine — the UI never crashes during a live demo.

---

## Providers

The backend uses an OpenAI-compatible `chat.completions` call, so one client
covers all of these:

| Provider | Key | Base URL | Default model |
|---|---|---|---|
| OpenAI | `OPENAI_API_KEY` | `https://api.openai.com/v1` | `gpt-4o-mini` |
| Groq | `GROQ_API_KEY` | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |
| Gemini | `GEMINI_API_KEY` | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.0-flash` |
| Ollama / vLLM | any non-empty key | your local `/v1` URL | your model |

`ZEROVAGUE_MODEL` and `ZEROVAGUE_BASE_URL` override the defaults. In “auto-detect”
mode the app picks the provider from the pasted key format (`sk-`, `gsk_`,
`AIza`) or the first provider key found in `.env`.

A blank **API Key (Live Mode)** field means: use `.env` credentials if present,
otherwise stay in the deterministic offline demo. A pasted key routes answer
generation through the live model. The **Fast local gate** toggle only skips the
detector call when the local rules are very confident a prompt is clear; answers
still use the live model whenever a key is configured.

Hosted-provider failures are surfaced, not hidden: OpenAI, Groq and Gemini
errors raise `LiveAPIError` with the provider’s exact message (for example
`insufficient_quota` or `invalid_api_key`), and the UI adds the Gemini recovery
path. A completely blank key never raises and always keeps the offline demo.

---

## Habit memory

`user_prefs.json` stores only explicit decisions (button or typed clarification),
never auto-resolutions:

```json
{
  "version": 1,
  "users": {
    "judge_demo": {
      "events": [
        {
          "option": "Change my lab section (practical / laboratory batch)",
          "prompt": "I want to change my section.",
          "confusing_word": "section",
          "source": "button",
          "ts": "2026-11-27T08:12:03+00:00"
        }
      ]
    }
  }
}
```

Auto-resolve requires `ZEROVAGUE_MIN_SUPPORT` matching choices (default **2**) and
a strict lead over the runner-up option. Matching is fuzzy but content-weighted,
so *“Change my lab section”* and *“Change my theory section”* do not collide.
If history is tied or weak, zeroVague keeps asking instead of guessing.

Writes are atomic (`os.replace`) and the file is created on first use.

---

## Benchmark

```bash
python evaluate.py          # deterministic, free, no key needed
python evaluate.py --live   # same 20 prompts through the semantic detector
```

The offline report checks 10 clear + 10 ambiguous prompts against the local gate:

```
Detection quality
  Precision ..............  100.0%   target >= 85%   [PASS]
  Recall .................  100.0%   target >= 85%   [PASS]
  F1 score ...............  100.0%
  False Interception Rate     0.0%   target <  8%    [PASS]

Token economics (estimated, single-turn session)
  Baseline (silent guessing) .......    17,260 tokens
  zeroVague (intercept + answer) ...    10,220 tokens
  Savings multiplier ...............      1.69x
  Correction loops avoided .........        10 (~85s of compute)
```

Honesty note: this is a **curated regression suite** for a deterministic gate, so
100% is expected. `--live` runs the same labelled set through the semantic LLM
detector for an independent read. The token model is documented in
`evaluate.py` and `engine.py`: one wrong answer, one correction turn with the
wrong answer in context, and one retry — versus one detector pass.

---

## Rubric mapping

| Requirement | Where |
|---|---|
| Intercept before execution | `app.start_prompt()` stores a `pending` detection; no answer call happens until `resolve()` |
| Visual ambiguity heatmap | `engine.highlight_prompt()` + `.zv-mark` CSS, amber highlight |
| 1-click resolution | Option buttons in `render_pending()`; “Let me type” fallback |
| Remember habits / auto-resolve | `update_user_preference()`, `find_preference()`, `MIN_SUPPORT`, visible **Change** override |
| Token/compute savings | Sidebar metrics + “How these numbers are computed” ledger |
| Strict JSON | System prompt + `response_format` + `_extract_json()` + `_normalise_llm_detection()` |
| Robust demo | try/except around every API path; deterministic offline answers; atomic prefs writes |
| Benchmark proof | `evaluate.py` (precision, recall, FIR, multiplier) |

---

## Known limitations / next steps

* The local gate is heuristic; it is deliberately conservative, and the LLM
  detector is the semantic layer. A false interception is worse than a clear
  prompt passing.
* Savings are an **estimate** from a documented single-turn model, not measured
  billing. The dashboard separately shows real API usage for the session.
* Preferences are local and single-tenant; production would move them behind
  auth and a database.
* The 20-prompt benchmark is small and curated. Expanding it with adversarial
  prompts and inter-annotator labels is the next step.
* Streaming was omitted deliberately: the app calls the provider once, stores the
  answer, and renders it, which keeps reruns idempotent during a live demo.
