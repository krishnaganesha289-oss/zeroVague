"""Regression guard for the original PS-6 Clarity engine.

PS-6 must remain byte-identical and behaviourally stable. These tests replay
the live baseline captured from the original engine and assert that the
application still receives the same ambiguity decisions, interpretations,
and confirmation-only preference hints.

No production workspace may bypass or replace these behaviours.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from engine import AmbiguityFirewallEngine, PreferenceStore

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "tests" / "fixtures" / "ps6_live_baseline.json"
EXPECTED_ENGINE_SHA256_LF = (
    "f87bf04c0a2056f8c2aabbd7814510a3842bb5ff3e835e50457f654fb077af6a"
)


def normalized_engine_sha256() -> str:
    content = (ROOT / "engine.py").read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


class ScriptedLLM:
    """Return one canned response and record every call."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[dict] = []

    def complete(self, messages: list[dict], *, temperature: float = 0.2) -> str:
        self.calls.append({"messages": messages, "temperature": temperature})
        if len(self.calls) > 1:
            raise AssertionError("PS-6 called the LLM more than once for one prompt.")
        return self.response


class PS6RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.records = cls.fixture["records"]

    def make_engine(self, response: str) -> tuple[AmbiguityFirewallEngine, ScriptedLLM]:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        llm = ScriptedLLM(response)
        preferences = PreferenceStore(Path(temp_dir.name) / "prefs.json")
        return AmbiguityFirewallEngine(llm_client=llm, preference_store=preferences), llm

    def test_engine_source_hash_is_unchanged(self) -> None:
        self.assertEqual(normalized_engine_sha256(), EXPECTED_ENGINE_SHA256_LF)
        self.assertEqual(self.fixture["engine_sha256_lf"], EXPECTED_ENGINE_SHA256_LF)

    def test_live_baseline_replays_through_original_engine(self) -> None:
        for record in self.records:
            with self.subTest(prompt=record["prompt"]):
                expected = record["result"]
                engine, llm = self.make_engine(json.dumps(expected))

                actual = engine.detect_ambiguity(record["prompt"], user_id="regression")

                self.assertIsNone(actual.error)
                self.assertEqual(actual.is_ambiguous, expected["is_ambiguous"])
                self.assertEqual(actual.confusing_words, expected["confusing_words"])
                self.assertEqual(
                    [item.label for item in actual.interpretations],
                    [item["label"] for item in expected["interpretations"]],
                )
                self.assertEqual(
                    [item.rewritten_prompt for item in actual.interpretations],
                    [item["rewritten_prompt"] for item in expected["interpretations"]],
                )
                self.assertEqual(len(llm.calls), 1)
                self.assertEqual(llm.calls[0]["temperature"], 0.0)
                self.assertIn(
                    "ambiguity detection firewall",
                    llm.calls[0]["messages"][0]["content"].lower(),
                )

    def test_required_regression_prompts_are_ambiguous(self) -> None:
        required = {
            "Change the section.",
            "Make it better.",
            "Jaguar.",
            "Give priority to important customers.",
        }
        records = {record["prompt"]: record for record in self.records}

        for prompt in required:
            with self.subTest(prompt=prompt):
                expected = records[prompt]["result"]
                engine, _ = self.make_engine(json.dumps(expected))
                result = engine.detect_ambiguity(prompt, user_id="regression")

                self.assertTrue(result.is_ambiguous)
                self.assertGreaterEqual(len(result.interpretations), 2)

    def test_clear_instruction_keeps_original_normal_path(self) -> None:
        record = next(
            item
            for item in self.records
            if item["prompt"] == "Calculate the total available stock for SKU KB-204."
        )
        engine, _ = self.make_engine(json.dumps(record["result"]))

        result = engine.detect_ambiguity(record["prompt"], user_id="regression")

        self.assertFalse(result.is_ambiguous)
        self.assertEqual(result.interpretations, [])
        self.assertEqual(result.confusing_words, [])

    def test_preference_hint_never_auto_confirms_ambiguity(self) -> None:
        record = next(item for item in self.records if item["prompt"] == "Change the section.")
        expected = record["result"]
        engine, llm = self.make_engine(json.dumps(expected))

        for _ in range(3):
            engine.preferences.record_choice(
                "regression",
                engine.make_ambiguity_key(record["prompt"], expected["confusing_words"]),
                "interpret_1",
                "Edit a defined section of text.",
            )

        result = engine.detect_ambiguity(record["prompt"], user_id="regression")

        self.assertTrue(result.is_ambiguous)
        self.assertIsNotNone(result.suggested_preference)
        self.assertEqual(result.suggested_preference.interpretation_id, "interpret_1")
        self.assertEqual(len(result.interpretations), 3)
        self.assertEqual(len(llm.calls), 1)

    def test_engine_generate_final_answer_contract_is_unchanged(self) -> None:
        engine, llm = self.make_engine("A clear, direct answer.")

        result = engine.generate_final_answer("Give a direct answer.")

        self.assertEqual(result["ok"], "true")
        self.assertEqual(result["error"], "")
        self.assertEqual(result["answer"], "A clear, direct answer.")
        self.assertEqual(llm.calls[0]["temperature"], 0.2)
        self.assertIn(
            "user has clarified their intent",
            llm.calls[0]["messages"][0]["content"].lower(),
        )


if __name__ == "__main__":
    unittest.main()
