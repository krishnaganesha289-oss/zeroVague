"""Integration checks for chat history inside the Human-Agent workspace."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mentor_demo
from engine import AmbiguityResult

OLD_RESULT = {
    "id": "old-result",
    "request": "Reserve 50 units of KB-204.",
    "confirmed_intent": "Reserve 50 units of KB-204.",
    "task_type": "action",
    "answer": "The previous answer.",
    "answer_error": "",
    "answer_source": "Local model",
    "proposal_error": "",
    "image_subject": "warehouse",
}

OLD_PROPOSAL = {
    "proposal_id": "proposal-old",
    "status": "Awaiting human approval",
    "proposed_action": "Reserve 50 units of KB-204.",
    "risk_level": "high",
}


class FakeEngine:
    def __init__(self) -> None:
        self.answer_calls = 0

    def detect_ambiguity(self, prompt: str, user_id: str = "default") -> AmbiguityResult:
        return AmbiguityResult(
            is_ambiguous=False,
            original_prompt=prompt,
            literal_meaning="The request has one clear meaning.",
            confusing_words=[],
            interpretations=[],
            suggested_preference=None,
        )

    def generate_final_answer(self, prompt: str) -> dict[str, str]:
        self.answer_calls += 1
        return {"ok": "true", "error": "", "answer": "The new answer."}

    def _parse_json_response(self, text: str):
        return {}


class ChatHistoryIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "chat_history.json"
        self.state = SimpleNamespace(
            mentor_result=dict(OLD_RESULT),
            mentor_proposal=dict(OLD_PROPOSAL),
            mentor_proposal_error="",
            mentor_pending_intent=None,
            mentor_images=[],
            mentor_action_history=[],
            mentor_chat_id="old-chat",
            mentor_chat_history=[],
            active_workspace="Human-Agent Interaction",
            agent_request="old request",
        )
        self.state_patch = patch.object(mentor_demo.st, "session_state", self.state)
        self.state_patch.start()
        self.addCleanup(self.state_patch.stop)
        self.path_patch = patch.object(mentor_demo, "CHAT_HISTORY_PATH", self.path)
        self.path_patch.start()
        self.addCleanup(self.path_patch.stop)

    def test_new_request_archives_the_previous_chat(self) -> None:
        engine = FakeEngine()

        mentor_demo.handle_new_agent_request(engine, True, "Explain the Jaguar brand.")

        self.assertEqual(len(self.state.mentor_chat_history), 1)
        self.assertEqual(
            self.state.mentor_chat_history[0]["request"],
            OLD_RESULT["request"],
        )
        self.assertEqual(self.state.mentor_result["request"], "Explain the Jaguar brand.")
        self.assertNotEqual(self.state.mentor_chat_id, "old-chat")

    def test_proposal_decision_updates_the_archived_chat(self) -> None:
        proposal = dict(OLD_PROPOSAL)

        mentor_demo.record_proposal_decision(proposal, "approve")

        self.assertEqual(len(self.state.mentor_chat_history), 1)
        self.assertTrue(
            self.state.mentor_chat_history[0]["proposal_status"].startswith("Approved")
        )

    def test_new_chat_clears_the_workspace_without_a_page_refresh(self) -> None:
        mentor_demo.start_new_agent_chat()

        self.assertIsNone(self.state.mentor_result)
        self.assertIsNone(self.state.mentor_proposal)
        self.assertIsNone(self.state.mentor_pending_intent)
        self.assertEqual(self.state.mentor_action_history, [])
        self.assertFalse(hasattr(self.state, "agent_request"))
        self.assertEqual(len(self.state.mentor_chat_history), 1)


if __name__ == "__main__":
    unittest.main()
