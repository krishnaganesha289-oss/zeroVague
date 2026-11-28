"""Tests for the PS-6 app's isolated, persistent conversation store."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace


class ChatStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "ps6_chat_history.sqlite3"

    def store(self):
        from ps6_chat_store import ChatStore

        return ChatStore(self.path)

    def test_new_store_has_no_conversations(self) -> None:
        with self.store() as store:
            self.assertEqual(store.list_conversations(), [])

    def test_create_conversation_returns_its_id(self) -> None:
        with self.store() as store:
            chat_id = store.create_conversation("chat-one")
            self.assertEqual(chat_id, "chat-one")
            self.assertIsNotNone(store.get_conversation("chat-one"))

    def test_store_can_be_used_from_another_thread(self) -> None:
        with self.store() as store:
            store.create_conversation("thread-chat")
            result: list[str] = []

            def worker() -> None:
                result.extend(item["id"] for item in store.list_conversations())

            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()

        self.assertEqual(result, ["thread-chat"])

    def test_title_comes_from_first_user_message(self) -> None:
        from ps6_chat_store import title_from_messages

        messages = [
            {"role": "user", "content": "  Change the section.  "},
            {"role": "assistant", "content": "Which section?"},
        ]
        self.assertEqual(title_from_messages(messages), "Change the section.")

    def test_title_truncates_long_messages(self) -> None:
        from ps6_chat_store import title_from_messages

        title = title_from_messages(
            [{"role": "user", "content": "word " * 60}]
        )
        self.assertTrue(title.endswith("…"))
        self.assertLessEqual(len(title), 71)

    def test_saved_messages_keep_order_and_metadata(self) -> None:
        with self.store() as store:
            chat_id = store.create_conversation("chat-order")
            store.save_conversation(
                chat_id,
                [
                    {"role": "user", "content": "Change the section."},
                    {
                        "role": "assistant",
                        "content": "I found more than one meaning.",
                        "meta": {"type": "ambiguity_detected"},
                    },
                ],
                {"pending_ambiguity": {"manual_text": ""}},
            )
            record = store.get_conversation(chat_id)

        self.assertEqual(
            [message["role"] for message in record["messages"]],
            ["user", "assistant"],
        )
        self.assertEqual(
            record["messages"][1]["meta"], {"type": "ambiguity_detected"}
        )
        self.assertEqual(record["state"]["pending_ambiguity"]["manual_text"], "")
        self.assertEqual(record["title"], "Change the section.")

    def test_conversations_are_isolated(self) -> None:
        with self.store() as store:
            first = store.create_conversation("chat-a")
            second = store.create_conversation("chat-b")
            store.save_conversation(
                first,
                [{"role": "user", "content": "First question"}],
                {"pending_ambiguity": {"id": "first"}},
            )
            store.save_conversation(
                second,
                [{"role": "user", "content": "Second question"}],
                {"pending_ambiguity": {"id": "second"}},
            )
            first_record = store.get_conversation(first)
            second_record = store.get_conversation(second)

        self.assertEqual(first_record["messages"][0]["content"], "First question")
        self.assertEqual(second_record["messages"][0]["content"], "Second question")
        self.assertEqual(first_record["state"]["pending_ambiguity"]["id"], "first")
        self.assertEqual(second_record["state"]["pending_ambiguity"]["id"], "second")

    def test_list_conversations_is_newest_first(self) -> None:
        with self.store() as store:
            store.create_conversation("chat-old")
            store.save_conversation(
                "chat-old", [{"role": "user", "content": "Old"}], {}
            )
            store.create_conversation("chat-new")
            store.save_conversation(
                "chat-new", [{"role": "user", "content": "New"}], {}
            )
            conversations = store.list_conversations()

        self.assertEqual(
            [item["title"] for item in conversations], ["New", "Old"]
        )

    def test_saving_again_replaces_messages_instead_of_duplicating(self) -> None:
        with self.store() as store:
            store.create_conversation("chat-replace")
            messages = [{"role": "user", "content": "Only once"}]
            store.save_conversation("chat-replace", messages, {})
            store.save_conversation("chat-replace", messages, {})
            record = store.get_conversation("chat-replace")

        self.assertEqual(len(record["messages"]), 1)

    def test_clear_all_removes_every_conversation(self) -> None:
        with self.store() as store:
            store.create_conversation("chat-one")
            store.create_conversation("chat-two")
            store.clear_all()
            self.assertEqual(store.list_conversations(), [])
            self.assertIsNone(store.get_conversation("chat-one"))


class ConversationStateTests(unittest.TestCase):
    def test_snapshot_and_apply_restore_conversation_state(self) -> None:
        from ps6_chat_store import apply_conversation_state, snapshot_conversation_state

        session = SimpleNamespace(
            messages=[{"role": "user", "content": "Jaguar."}],
            pending_ambiguity={"manual_text": "car brand"},
            pending_interpretation_choice="interpret_2",
            selected_interpretation_details="car brand",
            manual_clarification_text="",
            generation_result="A Jaguar is a car brand.",
        )
        snapshot = snapshot_conversation_state(session)
        target = SimpleNamespace()

        apply_conversation_state(target, snapshot)

        self.assertEqual(target.messages, session.messages)
        self.assertEqual(
            target.pending_ambiguity, {"manual_text": "car brand"}
        )
        self.assertEqual(target.pending_interpretation_choice, "interpret_2")
        self.assertEqual(target.generation_result, "A Jaguar is a car brand.")

    def test_new_conversation_state_is_empty(self) -> None:
        from ps6_chat_store import new_conversation_state

        state = new_conversation_state()
        self.assertEqual(state["messages"], [])
        self.assertIsNone(state["pending_ambiguity"])
        self.assertIsNone(state["pending_interpretation_choice"])
        self.assertEqual(state["generation_result"], "")

    def test_clear_transient_state_keeps_navigation_and_user(self) -> None:
        from ps6_chat_store import clear_transient_state

        session = SimpleNamespace(
            messages=[{"role": "user", "content": "old"}],
            pending_ambiguity={"id": "old"},
            pending_interpretation_choice="interpret_1",
            selected_interpretation_details="old",
            manual_clarification_text="old",
            generation_result="old answer",
            active_page="AI Prompt Analyzer",
            user_id="demo_user",
            metrics={"clarifications_confirmed": 1},
        )

        clear_transient_state(session)

        self.assertEqual(session.messages, [])
        self.assertIsNone(session.pending_ambiguity)
        self.assertIsNone(session.pending_interpretation_choice)
        self.assertEqual(session.generation_result, "")
        self.assertEqual(session.active_page, "AI Prompt Analyzer")
        self.assertEqual(session.user_id, "demo_user")
        self.assertEqual(session.metrics, {"clarifications_confirmed": 1})

    def test_clearing_widget_keys_preserves_app_navigation(self) -> None:
        from ps6_chat_store import clear_chat_widget_state

        session = SimpleNamespace(
            active_page="AI Prompt Analyzer",
            user_id="demo_user",
            chat_id="chat-one",
            prompt_chat_input="old prompt",
            select_interpretation_interpret_1=True,
            cancel_pending_prompt=True,
        )

        clear_chat_widget_state(session)

        self.assertEqual(session.active_page, "AI Prompt Analyzer")
        self.assertEqual(session.user_id, "demo_user")
        self.assertEqual(session.chat_id, "chat-one")
        for name in (
            "prompt_chat_input",
            "select_interpretation_interpret_1",
            "cancel_pending_prompt",
        ):
            self.assertFalse(hasattr(session, name))

    def test_state_json_survives_a_round_trip(self) -> None:
        from ps6_chat_store import (
            apply_conversation_state,
            snapshot_conversation_state,
        )

        session = SimpleNamespace(
            messages=[{"role": "user", "content": "Say hi"}],
            pending_ambiguity={"manual_text": "details"},
            pending_interpretation_choice="interpret_1",
            selected_interpretation_details="details",
            manual_clarification_text="details",
            generation_result="Hi",
        )
        encoded = json.dumps(snapshot_conversation_state(session))

        target = SimpleNamespace()
        apply_conversation_state(target, json.loads(encoded))

        self.assertEqual(target.messages[0]["content"], "Say hi")
        self.assertEqual(target.pending_ambiguity["manual_text"], "details")


if __name__ == "__main__":
    unittest.main()
