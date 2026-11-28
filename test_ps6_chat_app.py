"""Integration checks for the PS-6 app's chat management layer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app
from engine import AmbiguityResult, Interpretation
from ps6_chat_store import ChatStore


class FakeEngine:
    def __init__(self, result: AmbiguityResult, answer: str = "Final answer.") -> None:
        self.result = result
        self.answer = answer
        self.preferences: list[tuple] = []
        self.answer_calls: list[str] = []

    def detect_ambiguity(self, prompt: str, user_id: str = "default") -> AmbiguityResult:
        return self.result

    def generate_final_answer(self, prompt: str) -> dict[str, str]:
        self.answer_calls.append(prompt)
        return {"ok": "true", "error": "", "answer": self.answer}

    def update_user_preference(
        self, user_id: str, original_prompt: str, confusing_words: list[str],
        interpretation: Interpretation,
    ) -> None:
        self.preferences.append((user_id, original_prompt, interpretation.id))


def ambiguous_result(prompt: str) -> AmbiguityResult:
    return AmbiguityResult(
        is_ambiguous=True,
        original_prompt=prompt,
        literal_meaning="The request can be read in more than one way.",
        confusing_words=["section"],
        interpretations=[
            Interpretation(
                id="interpret_1",
                label="Report section",
                description="A section of the report.",
                rewritten_prompt="Apply the request to the report section.",
            )
        ],
        suggested_preference=None,
    )


def clear_result(prompt: str) -> AmbiguityResult:
    return AmbiguityResult(
        is_ambiguous=False,
        original_prompt=prompt,
        literal_meaning="The request has one clear meaning.",
        confusing_words=[],
        interpretations=[],
        suggested_preference=None,
    )


class ChatManagementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = ChatStore(Path(self.temp_dir.name) / "chat.sqlite3")
        self.addCleanup(self.store.close)
        self.session = SimpleNamespace(
            chat_id="chat-old",
            messages=[{"role": "user", "content": "Change the section."}],
            pending_ambiguity={"manual_text": "car brand"},
            pending_interpretation_choice="interpret_1",
            selected_interpretation_details="car brand",
            manual_clarification_text="car brand",
            generation_result="",
            active_page="AI Prompt Analyzer",
            user_id="demo_user",
            metrics={"clarifications_confirmed": 0},
            chat_new_chat_pending=False,
            chat_open_pending=None,
            chat_clear_history_pending=False,
        )
        self.patcher = patch.object(app, "get_chat_store", return_value=self.store)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_new_chat_archives_current_chat_and_clears_pending(self) -> None:
        with patch.object(app.st, "session_state", self.session):
            new_id = app.start_new_chat()

        archived = self.store.get_conversation("chat-old")
        self.assertEqual(archived["messages"][0]["content"], "Change the section.")
        self.assertEqual(archived["state"]["pending_ambiguity"]["manual_text"], "car brand")
        self.assertEqual(self.session.chat_id, new_id)
        self.assertNotEqual(new_id, "chat-old")
        self.assertEqual(self.session.messages, [])
        self.assertIsNone(self.session.pending_ambiguity)
        self.assertEqual(self.session.active_page, "AI Prompt Analyzer")
        self.assertEqual(self.session.user_id, "demo_user")
        self.assertEqual(self.session.metrics, {"clarifications_confirmed": 0})

    def test_opening_a_chat_restores_its_pending_state(self) -> None:
        self.store.create_conversation(
            "chat-one",
            state={"messages": [], "pending_ambiguity": {"id": "one"}},
        )
        self.store.save_conversation(
            "chat-one",
            [{"role": "user", "content": "Jaguar."}],
            {
                "messages": [{"role": "user", "content": "Jaguar."}],
                "pending_ambiguity": {"id": "one"},
                "pending_interpretation_choice": None,
                "selected_interpretation_details": "",
                "manual_clarification_text": "",
                "generation_result": "",
            },
        )
        with patch.object(app.st, "session_state", self.session):
            opened = app.open_saved_chat("chat-one")

        self.assertTrue(opened)
        self.assertEqual(self.session.chat_id, "chat-one")
        self.assertEqual(self.session.messages[0]["content"], "Jaguar.")
        self.assertEqual(self.session.pending_ambiguity["id"], "one")
        self.assertEqual(self.session.active_page, "AI Prompt Analyzer")

    def test_new_chat_does_not_reuse_an_old_pending_confirmation(self) -> None:
        with patch.object(app.st, "session_state", self.session):
            app.start_new_chat()

        self.assertIsNone(self.session.pending_ambiguity)
        self.assertIsNone(self.session.pending_interpretation_choice)
        self.assertEqual(self.session.generation_result, "")

    def test_clear_history_removes_all_conversations(self) -> None:
        with patch.object(app.st, "session_state", self.session):
            app.clear_chat_history()

        self.assertEqual(self.store.list_conversations(), [])
        self.assertEqual(self.session.messages, [])
        self.assertIsNone(self.session.pending_ambiguity)

    def test_ambiguous_prompt_pauses_and_is_persisted(self) -> None:
        engine = FakeEngine(ambiguous_result("Change the section."))
        session = SimpleNamespace(
            chat_id="chat-prompt",
            messages=[],
            pending_ambiguity=None,
            pending_interpretation_choice=None,
            selected_interpretation_details="",
            manual_clarification_text="",
            generation_result="",
            detection_history=[],
            user_id="demo_user",
            metrics={"clarifications_confirmed": 0, "tokens_saved": 0,
                     "compute_seconds_saved": 0.0},
        )
        with patch.object(app.st, "session_state", session):
            app.handle_new_prompt(engine, "Change the section.")

        self.assertIsNotNone(session.pending_ambiguity)
        self.assertEqual(engine.answer_calls, [])
        record = self.store.get_conversation("chat-prompt")
        self.assertEqual(record["messages"][0]["content"], "Change the section.")
        self.assertIsNotNone(record["state"]["pending_ambiguity"])

    def test_clear_prompt_generates_answer_and_is_persisted(self) -> None:
        engine = FakeEngine(clear_result("Summarize this."), "A short summary.")
        session = SimpleNamespace(
            chat_id="chat-clear",
            messages=[],
            pending_ambiguity=None,
            pending_interpretation_choice=None,
            selected_interpretation_details="",
            manual_clarification_text="",
            generation_result="",
            detection_history=[],
            user_id="demo_user",
            metrics={"clarifications_confirmed": 0, "tokens_saved": 0,
                     "compute_seconds_saved": 0.0},
        )
        with patch.object(app.st, "session_state", session):
            app.handle_new_prompt(engine, "Summarize this.")

        self.assertEqual(engine.answer_calls, ["Summarize this."])
        self.assertEqual(session.generation_result, "A short summary.")
        record = self.store.get_conversation("chat-clear")
        self.assertEqual(record["state"]["generation_result"], "A short summary.")

    def test_confirmation_records_preference_and_answer(self) -> None:
        engine = FakeEngine(ambiguous_result("Change the section."), "Done.")
        session = SimpleNamespace(
            chat_id="chat-confirm",
            messages=[],
            pending_ambiguity={
                "result": ambiguous_result("Change the section.").to_dict(),
                "manual_text": "",
                "selected_interpretation_id": None,
            },
            pending_interpretation_choice=None,
            selected_interpretation_details="",
            manual_clarification_text="",
            generation_result="",
            user_id="demo_user",
            metrics={"clarifications_confirmed": 0, "tokens_saved": 0,
                     "compute_seconds_saved": 0.0},
        )
        interpretation = Interpretation(
            id="interpret_1",
            label="Report section",
            description="A section of the report.",
            rewritten_prompt="Apply the request to the report section.",
        )
        with patch.object(app.st, "session_state", session):
            app.resolve_ambiguity(engine, interpretation, "selected interpretation")

        self.assertEqual(len(engine.preferences), 1)
        self.assertEqual(session.generation_result, "Done.")
        self.assertIsNone(session.pending_ambiguity)
        record = self.store.get_conversation("chat-confirm")
        self.assertEqual(record["state"]["generation_result"], "Done.")


if __name__ == "__main__":
    unittest.main()
