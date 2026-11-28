# PS-6 architecture lock

PS-6 Clarity is the shared, original intelligence layer. `engine.py` is
preserved byte-for-byte; PS-1, PS-2, and PS-3 call it through its existing
interface and add only application-level processing after the original PS-6
workflow completes.

## Invariant

- `engine.py` is not modified, replaced, refactored, or retrained.
- Normalized source hash (CRLF converted to LF):
  `f87bf04c0a2056f8c2aabbd7814510a3842bb5ff3e835e50457f654fb077af6a`
- Git blob hash: `d46ad22ccc518f418ce4427a13a3f398a290a22f`
- The original ambiguity detection, prompts, JSON schema, interpretations,
  preference hints, confirmation workflow, rewritten intent, and normal clear
  path are unchanged.
- Preference memory remains a hint. It never confirms an interpretation or
  starts an application workflow on its own.

## How each workspace uses PS-6

| Workspace | PS-6 call | Application-level extension |
|---|---|---|
| PS-1 Knowledge Intelligence | `detect_ambiguity(..., user_id="mentor_knowledge_user")`, then `generate_final_answer` | `knowledge_intelligence.py`: page-aware source parsing, Knowledge Decision Pack, deterministic citation/evidence validation |
| PS-2 Smart Inventory | `detect_ambiguity(..., user_id="mentor_inventory_analyst")` and existing inventory form checkpoints | `inventory_intelligence.py`: SKU, quantity, stock, date, and allocation-policy validation against the ledger |
| PS-3 Human-Agent Interaction | `detect_ambiguity(..., user_id="mentor_demo_user")`, then answer and proposal generation | `inventory_intelligence.py` proposal validation: ledger checks, human-review requirement, blocking findings before approval |

No domain logic was added to `engine.py`. The new modules are independent and
import the original engine only through its public methods.

## Regression evidence

Run:

```bash
python -m unittest -v test_ps6_regression
python -m unittest discover -v
```

`test_ps6_regression.py` checks:

- the normalized `engine.py` source hash;
- replay of the captured live baseline in `tests/fixtures/ps6_live_baseline.json`;
- the four required ambiguity prompts: "Change the section.", "Make it better.",
  "Jaguar.", and "Give priority to important customers.";
- a clear instruction still follows the normal path;
- preference hints never auto-confirm;
- the original `generate_final_answer` contract and prompts.

## Original PS-6 app conversation layer

`app.py` gained a New Chat button, Chat History sidebar, and per-conversation
isolation through the application-level module `ps6_chat_store.py`. Chat data
lives in the local SQLite file `ps6_chat_history.sqlite3` (gitignored) with one
row per conversation and one row per message; no conversation state is stored
in `engine.py` or in `user_prefs.json`. New Chat clears only temporary
conversation state — saved preference memory is untouched and confirmation is
still required for every ambiguous prompt.

## Known local-model limitation

The live baseline was captured with the local `gemma3:4b` model. It classified
"Summarize this document in three bullet points." as ambiguous (a false
positive). This is original PS-6 behaviour and was intentionally not changed.
The application still requires the user to confirm or clarify before running.
A larger model can be selected through `MODEL_NAME` without touching PS-6.
