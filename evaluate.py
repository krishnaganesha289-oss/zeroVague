"""
evaluate.py — the hackathon proof for zeroVague.

What this script does
---------------------
1. Runs 20 labelled prompts (10 clear, 10 ambiguous) through the *same*
   deterministic detector that powers zeroVague's offline fallback.
2. Prints detection precision, recall, F1, accuracy and the False Interception
   Rate (the metric that matters most for UX).
3. Estimates the token economics of silent guessing vs. interception and
   prints a savings multiplier.

Why the mock/dummy detector?
----------------------------
The rubric asks for a reproducible benchmark, not a benchmark that depends on
an API key and a provider's mood. `mock_detect_ambiguity()` below is a thin,
documented wrapper around engine.analyze_offline(). It is the exact code path
the live app uses when no key is configured, so the numbers are meaningful and
stable across runs.

Run:
    python evaluate.py                # offline, zero API cost, deterministic
    python evaluate.py --live         # benchmark the real LLM detector (needs key)

Exit code is 0 when all rubric targets pass, 2 otherwise (CI-friendly).
"""

from __future__ import annotations

import argparse
import sys
from typing import Callable

import engine

# ---------------------------------------------------------------------------
# Dataset: 10 clear + 10 ambiguous, balanced across realistic domains.
# Labels are ground truth written by hand, not derived from the detector.
# ---------------------------------------------------------------------------
PROMPTS: list[dict] = [
    # ---------------------------- AMBIGUOUS --------------------------------
    {
        "id": 1,
        "text": "I want to change my section.",
        "ambiguous": True,
        "domain": "Campus",
        "why": "'section' could mean theory or lab; the action differs.",
    },
    {
        "id": 2,
        "text": "Allocate the remaining stock.",
        "ambiguous": True,
        "domain": "Supply chain",
        "why": "Allocation policy (FIFO backorders vs. new demand) is unstated.",
    },
    {
        "id": 3,
        "text": "Can you fix the bug?",
        "ambiguous": True,
        "domain": "Engineering",
        "why": "No bug identified, no expected behaviour.",
    },
    {
        "id": 4,
        "text": "Make the report better.",
        "ambiguous": True,
        "domain": "Writing",
        "why": "'Better' has no success criterion (shorter? clearer? data-backed?).",
    },
    {
        "id": 5,
        "text": "Send it to the team.",
        "ambiguous": True,
        "domain": "Email",
        "why": "'it' has no referent, and 'the team' is underspecified.",
    },
    {
        "id": 6,
        "text": "Schedule the meeting for later.",
        "ambiguous": True,
        "domain": "Calendar",
        "why": "'Later' is not a time.",
    },
    {
        "id": 7,
        "text": "Update the database.",
        "ambiguous": True,
        "domain": "Data",
        "why": "Data update vs. schema update; no rows/fields named.",
    },
    {
        "id": 8,
        "text": "Reduce the latency.",
        "ambiguous": True,
        "domain": "Performance",
        "why": "No target, no component, no budget.",
    },
    {
        "id": 9,
        "text": "Improve the onboarding flow.",
        "ambiguous": True,
        "domain": "Product",
        "why": "Speed, clarity, or conversion? The redesign differs.",
    },
    {
        "id": 10,
        "text": "Use the new model.",
        "ambiguous": True,
        "domain": "AI",
        "why": "Quality model vs. cheap/fast model; 'new' has no referent.",
    },
    # ------------------------------ CLEAR ----------------------------------
    {
        "id": 11,
        "text": "Convert 512 GB to MB and show the result in a table.",
        "ambiguous": False,
        "domain": "Math",
        "why": "Explicit input, unit and output format.",
    },
    {
        "id": 12,
        "text": "Summarize this paragraph in exactly 3 bullet points: remote work reduces commuting time but can blur work-life boundaries.",
        "ambiguous": False,
        "domain": "Writing",
        "why": "Source, count and format are pinned down.",
    },
    {
        "id": 13,
        "text": "Write a Python function that returns the nth Fibonacci number using memoization.",
        "ambiguous": False,
        "domain": "Code",
        "why": "Language, behaviour and technique specified.",
    },
    {
        "id": 14,
        "text": "Translate 'Good morning' into Japanese and provide the romaji pronunciation.",
        "ambiguous": False,
        "domain": "Language",
        "why": "Exact string, target language and output extras.",
    },
    {
        "id": 15,
        "text": "Delete all rows from the orders table where status = 'cancelled' and created_at < '2024-01-01'.",
        "ambiguous": False,
        "domain": "SQL",
        "why": "Table, predicate and cut-off date are explicit.",
    },
    {
        "id": 16,
        "text": "Create a SQL query that returns the top 5 customers by total revenue in 2025.",
        "ambiguous": False,
        "domain": "SQL",
        "why": "Metric, ranking, count and period specified.",
    },
    {
        "id": 17,
        "text": "Explain the difference between TCP and UDP in under 100 words.",
        "ambiguous": False,
        "domain": "Networking",
        "why": "Subject pair and length constraint specified.",
    },
    {
        "id": 18,
        "text": "Compute the mean and standard deviation of [2, 4, 4, 4, 5, 5, 7, 9].",
        "ambiguous": False,
        "domain": "Stats",
        "why": "Operation and exact data supplied.",
    },
    {
        "id": 19,
        "text": "Refactor the get_user() function in auth.py to use a single database query.",
        "ambiguous": False,
        "domain": "Code",
        "why": "Named symbol, file and target technique.",
    },
    {
        "id": 20,
        "text": "Add a dark mode toggle to the settings page of our React app using Tailwind CSS.",
        "ambiguous": False,
        "domain": "Frontend",
        "why": "Feature, location, framework and styling system named.",
    },
]

# Rubric targets (documented in the README).
TARGET_PRECISION = 0.85
TARGET_RECALL = 0.85
TARGET_FIR = 0.08  # False Interception Rate: < 8% of clear prompts


# ---------------------------------------------------------------------------
# Detector under test
# ---------------------------------------------------------------------------
def mock_detect_ambiguity(prompt: str, user_id: str = "benchmark") -> dict:
    """Deterministic stand-in for engine.detect_ambiguity().

    It deliberately does NOT call an LLM: the benchmark must be reproducible and
    free. Behaviour is identical to the app's no-key fallback, including the
    required JSON-shaped return contract.
    """
    result = engine.analyze_offline(prompt)
    result["_meta"]["user_id"] = user_id
    result["_meta"]["detector"] = "mock/offline-rule-gate"
    return result


def live_detector(provider: str, model: str | None) -> Callable[[str], dict]:
    """Optional: benchmark the real LLM detector (costs tokens)."""
    client = engine.LLMClient(provider=provider, model=model)
    if not client.available:
        print("[ERROR] --live requires an API key (env var or .env).")
        raise SystemExit(2)
    print(f"[LIVE] Detector model: {client.model} @ {client.base_url}\n")

    def _detect(prompt: str) -> dict:
        # fast_gate=False so every prompt actually reaches the model: this is a
        # benchmark of detection quality, not of the cost optimisation.
        return engine.detect_ambiguity(
            prompt, "benchmark", client=client, fast_gate=False
        )

    return _detect


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def compute_metrics(rows: list[dict]) -> dict:
    tp = sum(1 for r in rows if r["expected"] and r["predicted"])
    fp = sum(1 for r in rows if not r["expected"] and r["predicted"])
    tn = sum(1 for r in rows if not r["expected"] and not r["predicted"])
    fn = sum(1 for r in rows if r["expected"] and not r["predicted"])

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
    false_interception_rate = _safe_div(fp, fp + tn)  # over all clear prompts
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "fir": false_interception_rate,
    }


def token_report(rows: list[dict]) -> dict:
    """Estimate baseline vs. zeroVague token spend.

    Assumptions (also printed in the report):
      * One answer costs ~320 completion tokens.
      * A missed ambiguous prompt triggers one correction loop: a wrong answer
        (+320), the user's correction with the wrong answer still in context
        (+420), and a second answer (+320).
      * A correct interception pays one detector call (~220 in + 120 out = 340)
        and then a single clean answer.
      * Clear prompts cost one answer either way; zeroVague adds a tiny local
        gate (~8 tokens) and no detector call.
    """
    baseline_total = 0
    zv_total = 0
    detector_overhead = 0
    loops_avoided = 0
    detector_cost = 220 + 120

    for row in rows:
        prompt_tokens = engine.estimate_tokens(row["text"])
        expected = row["expected"]
        predicted = row["predicted"]

        # Baseline: the world without a firewall.
        base = prompt_tokens + 320
        if expected:
            base += 320 + 420 + 320  # wrong answer + correction context + retry
        baseline_total += base

        # zeroVague: a missed interception still pays the baseline; a hit pays
        # the detector plus one clean answer.
        if expected and not predicted:
            zv_total += base
        else:
            cost = prompt_tokens + 320 + 8
            if predicted:
                cost += detector_cost
                detector_overhead += detector_cost
                if not expected:  # false positive pays clarification overhead
                    cost += 60
                else:
                    loops_avoided += 1
            zv_total += cost

    return {
        "baseline": baseline_total,
        "zerovague": zv_total,
        "saved": baseline_total - zv_total,
        "multiplier": _safe_div(baseline_total, zv_total),
        "detector_overhead": detector_overhead,
        "loops_avoided": loops_avoided,
    }


# ---------------------------------------------------------------------------
# Report rendering (ASCII only, so it looks the same in every terminal)
# ---------------------------------------------------------------------------
LINE = "=" * 100
THIN = "-" * 100


def _truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "~"


def print_report(rows: list[dict], m: dict, tokens: dict, detector_name: str) -> None:
    print(LINE)
    print(" zeroVague :: Ambiguity Firewall Benchmark")
    print(LINE)
    print(f" Dataset ....... {len(rows)} prompts (10 clear / 10 ambiguous)")
    print(f" Detector ...... {detector_name}")
    print(THIN)
    print(f" {'#':>3}  {'Prompt':<54} {'Expected':<9} {'Predicted':<9} {'Result':<6}")
    print(THIN)

    for row in rows:
        expected = "AMBIG" if row["expected"] else "CLEAR"
        predicted = "AMBIG" if row["predicted"] else "CLEAR"
        if row["expected"] and row["predicted"]:
            result = "TP"
        elif not row["expected"] and row["predicted"]:
            result = "FP"
        elif not row["expected"] and not row["predicted"]:
            result = "TN"
        else:
            result = "FN"
        print(
            f" {row['id']:>3}  {_truncate(row['text'], 54):<54} "
            f"{expected:<9} {predicted:<9} {result:<6}"
        )

    print(THIN)
    print(" Confusion matrix")
    print(f"                       Predicted AMBIG    Predicted CLEAR")
    print(f"   Actual AMBIG            TP={m['tp']:<3}            FN={m['fn']:<3}")
    print(f"   Actual CLEAR            FP={m['fp']:<3}            TN={m['tn']:<3}")
    print(THIN)

    def check(value: float, op: str, target: float) -> str:
        passed = value >= target if op == ">=" else value <= target
        return "PASS" if passed else "FAIL"

    print(" Detection quality")
    print(f"   Precision .............. {m['precision'] * 100:6.1f}%   target >= {TARGET_PRECISION * 100:.0f}%   [{check(m['precision'], '>=', TARGET_PRECISION)}]")
    print(f"   Recall ................. {m['recall'] * 100:6.1f}%   target >= {TARGET_RECALL * 100:.0f}%   [{check(m['recall'], '>=', TARGET_RECALL)}]")
    print(f"   F1 score ............... {m['f1'] * 100:6.1f}%")
    print(f"   Accuracy ............... {m['accuracy'] * 100:6.1f}%")
    print(f"   False Interception Rate  {m['fir'] * 100:6.1f}%   target <  {TARGET_FIR * 100:.0f}%    [{check(m['fir'], '<=', TARGET_FIR)}]")
    print(THIN)

    print(" Token economics (estimated, single-turn session)")
    print(f"   Baseline (silent guessing) ....... {tokens['baseline']:>9,} tokens")
    print(f"   zeroVague (intercept + answer) ... {tokens['zerovague']:>9,} tokens")
    print(f"   Tokens saved ..................... {tokens['saved']:>9,} tokens")
    print(f"   Savings multiplier ............... {tokens['multiplier']:>9.2f}x")
    print(f"   Detector overhead ................ {tokens['detector_overhead']:>9,} tokens")
    print(f"   Correction loops avoided ......... {tokens['loops_avoided']:>9} (~{tokens['loops_avoided'] * 8.5:.0f}s of compute)")
    print(THIN)
    print(" Note: this is a curated regression suite for the deterministic gate.")
    print(" Run `python evaluate.py --live` to benchmark the semantic LLM detector on")
    print(" the same 20 prompts (requires an API key).")
    print(THIN)

    all_passed = (
        m["precision"] >= TARGET_PRECISION
        and m["recall"] >= TARGET_RECALL
        and m["fir"] <= TARGET_FIR
        and tokens["multiplier"] > 1.0
    )
    verdict = "PASS" if all_passed else "FAIL"
    print(f" VERDICT: {verdict}")
    if all_passed:
        print(" zeroVague intercepts ambiguity without spraying false alarms,")
        print(" and pays for its own detector call in the process.")
    else:
        print(" Review the failed target(s) above before demoing these numbers.")
    print(LINE)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="zeroVague ambiguity benchmark")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use the real LLM detector instead of the deterministic mock (costs tokens).",
    )
    parser.add_argument("--provider", default="auto", help="openai | groq | gemini | custom")
    parser.add_argument("--model", default=None, help="Override the detector model")
    args = parser.parse_args()

    # Windows consoles default to cp1252; make output safe if a provider/model
    # name contains non-ASCII characters.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    if args.live:
        try:
            detect = live_detector(args.provider, args.model)
            detector_name = f"LLM detector (live, {args.provider})"
        except SystemExit:
            raise
        except Exception as exc:
            print(f"[ERROR] Could not initialise live detector: {exc}")
            return 2
    else:
        detect = mock_detect_ambiguity
        detector_name = "mock detector (deterministic local rule gate)"

    rows: list[dict] = []
    for item in PROMPTS:
        try:
            result = detect(item["text"])
            predicted = bool(result.get("is_ambiguous"))
            source = result.get("_meta", {}).get("source", "unknown")
        except Exception as exc:  # a benchmark should report, not crash
            print(f"[WARN] prompt #{item['id']} failed: {exc}")
            predicted, source = False, "error"
        rows.append(
            {
                "id": item["id"],
                "text": item["text"],
                "expected": item["ambiguous"],
                "predicted": predicted,
                "domain": item["domain"],
                "source": source,
            }
        )

    metrics = compute_metrics(rows)
    tokens = token_report(rows)
    print_report(rows, metrics, tokens, detector_name)

    all_passed = (
        metrics["precision"] >= TARGET_PRECISION
        and metrics["recall"] >= TARGET_RECALL
        and metrics["fir"] <= TARGET_FIR
        and tokens["multiplier"] > 1.0
    )
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
