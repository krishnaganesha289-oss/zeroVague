"""Persistent, isolated conversation storage for the original PS-6 app.

This module is deliberately independent of ``engine.py``. It stores each chat
as its own conversation row with its own messages and its own temporary
clarification/confirmation state. Restoring a chat never changes navigation or
preference data, and a new chat never executes an earlier pending instruction.
"""

from __future__ import annotations

import functools
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CHAT_DB = Path(__file__).with_name("ps6_chat_history.sqlite3")

CONVERSATION_STATE_KEYS = (
    "messages",
    "pending_ambiguity",
    "pending_interpretation_choice",
    "selected_interpretation_details",
    "manual_clarification_text",
    "generation_result",
)

_WIDGET_KEYS = (
    "prompt_chat_input",
    "continue_selected_interpretation",
    "confirm_selected_interpretation",
    "change_selected_interpretation",
    "confirm_manual_intention",
    "cancel_pending_prompt",
)
_WIDGET_PREFIXES = ("select_interpretation_",)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_conversation_state() -> dict[str, Any]:
    """Return the empty temporary state every new conversation starts with."""
    return {
        "messages": [],
        "pending_ambiguity": None,
        "pending_interpretation_choice": None,
        "selected_interpretation_details": "",
        "manual_clarification_text": "",
        "generation_result": "",
    }


def snapshot_conversation_state(session: Any) -> dict[str, Any]:
    """Copy only per-conversation state out of a Streamlit-like session."""
    defaults = new_conversation_state()
    return {
        key: getattr(session, key, defaults[key])
        for key in CONVERSATION_STATE_KEYS
    }


def apply_conversation_state(session: Any, state: dict[str, Any] | None) -> None:
    """Restore per-conversation state without touching navigation or preferences."""
    defaults = new_conversation_state()
    values = state or {}
    for key in CONVERSATION_STATE_KEYS:
        setattr(session, key, values.get(key, defaults[key]))


def clear_transient_state(session: Any) -> None:
    """Reset the active conversation's temporary state in place."""
    apply_conversation_state(session, new_conversation_state())


def clear_chat_widget_state(session: Any) -> None:
    """Remove widget keys belonging to an old prompt, keeping app navigation."""
    for name in list(vars(session).keys()):
        if name in _WIDGET_KEYS or name.startswith(_WIDGET_PREFIXES):
            delattr(session, name)


def title_from_messages(messages: list[dict[str, Any]]) -> str:
    """Build a short conversation title from the first user message."""
    for message in messages:
        if message.get("role") != "user":
            continue
        text = " ".join(str(message.get("content") or "").split())
        if text:
            return text[:70] + "…" if len(text) > 70 else text
    return "New chat"


def _thread_safe(method):
    """Streamlit reruns can use a cached store from different threads."""

    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapped


class ChatStore:
    """SQLite-backed store with one isolated record per conversation."""

    def __init__(self, path: Path | str = DEFAULT_CHAT_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def __enter__(self) -> "ChatStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @_thread_safe
    def close(self) -> None:
        self.connection.close()

    def _initialize(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                state_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS chat_messages_conversation_idx
                ON chat_messages(conversation_id, seq);
            """
        )
        self.connection.commit()

    @_thread_safe
    def create_conversation(
        self,
        chat_id: str | None = None,
        title: str = "New chat",
        state: dict[str, Any] | None = None,
    ) -> str:
        identifier = chat_id or uuid.uuid4().hex
        timestamp = _now()
        self.connection.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at, state_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                identifier,
                title or "New chat",
                timestamp,
                timestamp,
                json.dumps(state or new_conversation_state()),
            ),
        )
        self.connection.commit()
        return identifier

    @_thread_safe
    def get_conversation(self, chat_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM conversations WHERE id = ?", (chat_id,)
        ).fetchone()
        if row is None:
            return None
        message_rows = self.connection.execute(
            "SELECT role, content, meta_json FROM chat_messages "
            "WHERE conversation_id = ? ORDER BY seq ASC, id ASC",
            (chat_id,),
        ).fetchall()
        messages = [
            {
                "role": item["role"],
                "content": item["content"],
                "meta": json.loads(item["meta_json"] or "{}"),
            }
            for item in message_rows
        ]
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "state": json.loads(row["state_json"] or "{}"),
            "messages": messages,
        }

    @_thread_safe
    def save_conversation(
        self,
        chat_id: str,
        messages: list[dict[str, Any]],
        state: dict[str, Any] | None,
        title: str | None = None,
    ) -> None:
        row = self.connection.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (chat_id,)
        ).fetchone()
        if row is None:
            self.create_conversation(chat_id, title or title_from_messages(messages), state)
            return

        resolved_title = title or title_from_messages(messages)
        self.connection.execute(
            "UPDATE conversations SET title = ?, updated_at = ?, state_json = ? "
            "WHERE id = ?",
            (
                resolved_title,
                _now(),
                json.dumps(state or new_conversation_state()),
                chat_id,
            ),
        )
        self.connection.execute(
            "DELETE FROM chat_messages WHERE conversation_id = ?", (chat_id,)
        )
        for sequence, message in enumerate(messages):
            self.connection.execute(
                "INSERT INTO chat_messages "
                "(conversation_id, seq, role, content, meta_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    chat_id,
                    sequence,
                    str(message.get("role") or "assistant"),
                    str(message.get("content") or ""),
                    json.dumps(message.get("meta") or {}),
                    _now(),
                ),
            )
        self.connection.commit()

    @_thread_safe
    def list_conversations(self, limit: int = 30) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT c.id, c.title, c.created_at, c.updated_at, "
            "COUNT(m.id) AS message_count "
            "FROM conversations c LEFT JOIN chat_messages m "
            "ON m.conversation_id = c.id "
            "GROUP BY c.id ORDER BY c.updated_at DESC, c.rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    @_thread_safe
    def delete_conversation(self, chat_id: str) -> None:
        self.connection.execute(
            "DELETE FROM chat_messages WHERE conversation_id = ?", (chat_id,)
        )
        self.connection.execute(
            "DELETE FROM conversations WHERE id = ?", (chat_id,)
        )
        self.connection.commit()

    @_thread_safe
    def clear_all(self) -> None:
        self.connection.execute("DELETE FROM chat_messages")
        self.connection.execute("DELETE FROM conversations")
        self.connection.commit()
