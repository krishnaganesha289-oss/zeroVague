"""Tests for the application-level Human-Agent chat history."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from chat_history import (
    archive_current_chat,
    build_chat_entry,
    chat_history_label,
    clear_chat_history,
    clear_chat_history_file,
    format_chat_timestamp,
    load_chat_history,
    restore_chat,
    save_chat_history,
    start_new_chat,
    upsert_chat_entry,
)

RESULT = {
    "id": "result-1",
    "request": "Reserve 50 units of KB-204 for the customer.",
    "confirmed_intent": "Reserve exactly 50 units of KB-204.",
    "task_type": "action",
    "answer": "A draft answer that should be archived.",
    "answer_error": "",
    "answer_source": "Local model",
    "proposal_error": "",
    "image_subject": "warehouse",
}

PROPOSAL = {
    "proposal_id": "proposal-1",
    "status": "Awaiting human approval",
    "proposed_action": "Reserve 50 units of KB-204.",
    "risk_level": "high",
}


def make_state(**overrides):
    values = {
        "mentor_result": dict(RESULT),
        "mentor_proposal": dict(PROPOSAL),
        "mentor_proposal_error": "",
        "mentor_pending_intent": {"id": "pending-1"},
        "mentor_images": [{"title": "Warehouse"}],
        "mentor_action_history": [{"decision": "Approved for demo only"}],
        "mentor_chat_id": "chat-1",
        "mentor_chat_history": [],
        "active_workspace": "Human-Agent Interaction",
        "agent_request": "old request",
        "agent_mode_abc": "Choose a possible meaning",
        "ack_validation_proposal-1": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class ChatHistoryFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "chat_history.json"

    def test_load_missing_file_returns_empty(self) -> None:
        self.assertEqual(load_chat_history(self.path), [])

    def test_save_and_load_round_trip(self) -> None:
        entry = build_chat_entry(RESULT, PROPOSAL, [{"decision": "Approved"}], [])
        save_chat_history([entry], self.path)
        loaded = load_chat_history(self.path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["id"], entry["id"])
        self.assertEqual(loaded[0]["request"], RESULT["request"])

    def test_corrupt_file_returns_empty(self) -> None:
        self.path.write_text("not valid json", encoding="utf-8")
        self.assertEqual(load_chat_history(self.path), [])

    def test_load_ignores_malformed_entries(self) -> None:
        self.path.write_text(
            json.dumps([{"id": "ok"}, {"no_id": True}, "not a dict"]),
            encoding="utf-8",
        )
        self.assertEqual(load_chat_history(self.path), [{"id": "ok"}])

    def test_clear_file_removes_history(self) -> None:
        self.path.write_text("[]", encoding="utf-8")
        clear_chat_history_file(self.path)
        self.assertFalse(self.path.exists())


class ChatEntryTests(unittest.TestCase):
    def test_build_entry_copies_state(self) -> None:
        result = dict(RESULT)
        proposal = dict(PROPOSAL)
        action_history = [{"decision": "Approved"}]
        images = [{"title": "Warehouse"}]

        entry = build_chat_entry(
            result,
            proposal,
            action_history,
            images,
            chat_id="chat-1",
            created_at="2026-11-28T10:00:00+00:00",
        )

        result["answer"] = "mutated"
        proposal["status"] = "mutated"
        action_history[0]["decision"] = "mutated"
        images[0]["title"] = "mutated"

        self.assertEqual(entry["id"], "chat-1")
        self.assertEqual(entry["created_at"], "2026-11-28T10:00:00+00:00")
        self.assertEqual(entry["request"], RESULT["request"])
        self.assertEqual(entry["result"]["answer"], RESULT["answer"])
        self.assertEqual(entry["proposal"]["status"], PROPOSAL["status"])
        self.assertEqual(entry["action_history"][0]["decision"], "Approved")
        self.assertEqual(entry["images"][0]["title"], "Warehouse")
        self.assertEqual(entry["proposal_status"], PROPOSAL["status"])

    def test_upsert_replaces_same_chat_and_limits_history(self) -> None:
        first = build_chat_entry(RESULT, None, [], [], chat_id="chat-1")
        second = build_chat_entry(RESULT, None, [], [], chat_id="chat-2")
        updated = build_chat_entry(
            {**RESULT, "answer": "updated"},
            None,
            [],
            [],
            chat_id="chat-1",
        )

        history = upsert_chat_entry([first, second], updated, limit=2)

        self.assertEqual([entry["id"] for entry in history], ["chat-1", "chat-2"])
        self.assertEqual(history[0]["result"]["answer"], "updated")

    def test_label_truncates_long_requests(self) -> None:
        entry = {"request": "x" * 120}
        label = chat_history_label(entry)
        self.assertLessEqual(len(label), 80)
        self.assertTrue(label.endswith("..."))

    def test_format_timestamp_is_readable(self) -> None:
        entry = {"created_at": "2026-11-28T10:05:00+00:00"}
        self.assertIn("2026", format_chat_timestamp(entry))


class ChatStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "chat_history.json"

    def test_archive_current_chat_persists_and_reuses_id(self) -> None:
        state = make_state()

        entry = archive_current_chat(state, self.path)

        self.assertIsNotNone(entry)
        self.assertEqual(entry["id"], "chat-1")
        self.assertEqual(state.mentor_chat_id, "chat-1")
        self.assertEqual(len(load_chat_history(self.path)), 1)

        state.mentor_result = {**RESULT, "answer": "updated answer"}
        archive_current_chat(state, self.path)

        history = load_chat_history(self.path)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["result"]["answer"], "updated answer")

    def test_archive_without_result_does_nothing(self) -> None:
        state = make_state(mentor_result=None)
        self.assertIsNone(archive_current_chat(state, self.path))
        self.assertFalse(self.path.exists())

    def test_start_new_chat_archives_and_clears(self) -> None:
        state = make_state()

        entry = start_new_chat(state, self.path)

        self.assertEqual(entry["id"], "chat-1")
        self.assertEqual(len(state.mentor_chat_history), 1)
        self.assertIsNone(state.mentor_result)
        self.assertIsNone(state.mentor_pending_intent)
        self.assertIsNone(state.mentor_proposal)
        self.assertIsNone(state.mentor_images)
        self.assertEqual(state.mentor_action_history, [])
        self.assertNotEqual(state.mentor_chat_id, "chat-1")
        self.assertFalse(hasattr(state, "agent_request"))
        self.assertFalse(hasattr(state, "agent_mode_abc"))
        self.assertFalse(hasattr(state, "ack_validation_proposal-1"))
        self.assertEqual(state.active_workspace, "Human-Agent Interaction")

    def test_restore_chat_restores_archived_state(self) -> None:
        state = make_state()
        start_new_chat(state, self.path)

        restored = restore_chat(state, "chat-1", self.path)

        self.assertTrue(restored)
        self.assertEqual(state.mentor_result["request"], RESULT["request"])
        self.assertEqual(state.mentor_proposal["status"], PROPOSAL["status"])
        self.assertEqual(state.mentor_images[0]["title"], "Warehouse")
        self.assertEqual(state.mentor_action_history[0]["decision"], "Approved for demo only")
        self.assertIsNone(state.mentor_pending_intent)
        self.assertIsNone(state.mentor_proposal_error)
        self.assertEqual(state.mentor_chat_id, "chat-1")
        self.assertEqual(state.active_workspace, "Human-Agent Interaction")
        self.assertFalse(hasattr(state, "agent_request"))

    def test_restore_does_not_modify_the_navigation_widget(self) -> None:
        state = make_state(active_workspace="Dashboard")
        start_new_chat(state, self.path)

        restore_chat(state, "chat-1", self.path)

        self.assertEqual(state.active_workspace, "Dashboard")

    def test_restore_chat_archives_the_current_chat_first(self) -> None:
        state = make_state()
        archive_current_chat(state, self.path)
        state.mentor_chat_id = "chat-2"
        state.mentor_result = {**RESULT, "request": "A newer chat"}

        restore_chat(state, "chat-1", self.path)

        ids = {entry["id"] for entry in state.mentor_chat_history}
        self.assertIn("chat-1", ids)
        self.assertIn("chat-2", ids)
        self.assertEqual(state.mentor_result["request"], RESULT["request"])

    def test_restore_missing_chat_keeps_current_state(self) -> None:
        state = make_state()
        self.assertFalse(restore_chat(state, "missing", self.path))
        self.assertEqual(state.mentor_result["request"], RESULT["request"])
        self.assertEqual(state.mentor_chat_id, "chat-1")

    def test_clear_chat_history_removes_saved_entries(self) -> None:
        state = make_state()
        archive_current_chat(state, self.path)

        clear_chat_history(state, self.path)

        self.assertEqual(state.mentor_chat_history, [])
        self.assertEqual(load_chat_history(self.path), [])


if __name__ == "__main__":
    unittest.main()
