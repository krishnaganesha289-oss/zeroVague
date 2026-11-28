"""Application-level chat history for the Human-Agent Interaction workspace.

This module is deliberately independent of PS-6. It only archives and restores
the application state that surrounds an already-confirmed PS-6 interaction, so
the original clarity engine remains untouched.
"""

from __future__ import annotations

import copy
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HISTORY_LIMIT = 30
DEFAULT_HISTORY_PATH = Path(__file__).with_name("mentor_chat_history.json")

_AGENT_WIDGET_PREFIXES = (
    "agent_request",
    "agent_mode_",
    "agent_interpretation_",
    "agent_details_",
    "agent_manual_",
    "agent_confirm_",
    "agent_cancel_",
    "ack_validation_",
    "edited_action_",
    "approve_",
    "decline_",
    "clear_proposal_",
    "open_chat_",
    "clear_agent_history",
    "agent_new_chat",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _preview(text: Any, limit: int = 180) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def load_chat_history(path: str | Path = DEFAULT_HISTORY_PATH) -> list[dict[str, Any]]:
    """Load saved conversations, returning an empty list for missing or bad files."""

    history_path = Path(path)
    if not history_path.exists():
        return []
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    return [
        entry
        for entry in raw
        if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
    ]


def save_chat_history(
    history: list[dict[str, Any]],
    path: str | Path = DEFAULT_HISTORY_PATH,
) -> None:
    """Save the most recent conversations to a local JSON file."""

    history_path = Path(path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(
        json.dumps(history[:HISTORY_LIMIT], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def clear_chat_history_file(path: str | Path = DEFAULT_HISTORY_PATH) -> None:
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass


def build_chat_entry(
    result: dict[str, Any],
    proposal: dict[str, Any] | None = None,
    action_history: list[dict[str, Any]] | None = None,
    images: list[dict[str, Any]] | None = None,
    chat_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Create a detached snapshot of one completed conversation."""

    return {
        "id": chat_id or uuid.uuid4().hex,
        "created_at": created_at or _now_iso(),
        "request": str(result.get("request", "")),
        "confirmed_intent": str(result.get("confirmed_intent", "")),
        "answer_preview": _preview(result.get("answer", "")),
        "task_type": str(result.get("task_type", "answer")),
        "proposal_status": str(proposal.get("status", "")) if proposal else "",
        "result": copy.deepcopy(result),
        "proposal": copy.deepcopy(proposal) if proposal else None,
        "action_history": copy.deepcopy(list(action_history or [])),
        "images": copy.deepcopy(list(images or [])),
    }


def upsert_chat_entry(
    history: list[dict[str, Any]],
    entry: dict[str, Any],
    limit: int = HISTORY_LIMIT,
) -> list[dict[str, Any]]:
    """Put one chat at the front, replacing an older snapshot with the same id."""

    items = [item for item in history if item.get("id") != entry.get("id")]
    items.insert(0, entry)
    return items[:limit]


def chat_history_label(entry: dict[str, Any]) -> str:
    request = " ".join(str(entry.get("request", "")).split()) or "Untitled chat"
    if len(request) <= 80:
        return request
    return request[:77].rstrip() + "..."


def format_chat_timestamp(entry: dict[str, Any]) -> str:
    raw = str(entry.get("created_at", "")).strip()
    if not raw:
        return "Time not recorded"
    try:
        moment = datetime.fromisoformat(raw)
    except ValueError:
        return raw
    if moment.tzinfo is not None:
        moment = moment.astimezone()
    return moment.strftime("%b %d, %Y · %H:%M")


def _get(state: Any, key: str, default: Any = None) -> Any:
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def _set(state: Any, key: str, value: Any) -> None:
    if isinstance(state, dict):
        state[key] = value
    else:
        setattr(state, key, value)


def _delete(state: Any, key: str) -> None:
    if isinstance(state, dict):
        state.pop(key, None)
        return
    try:
        del state[key]
        return
    except (KeyError, TypeError):
        pass
    try:
        delattr(state, key)
    except AttributeError:
        pass


def _keys(state: Any) -> list[str]:
    if isinstance(state, dict):
        return list(state.keys())
    if hasattr(state, "keys"):
        try:
            return list(state.keys())
        except TypeError:
            pass
    return list(vars(state).keys())


def clear_agent_widget_state(state: Any) -> None:
    """Remove Human-Agent widget keys so a fresh chat starts with empty controls."""

    for key in _keys(state):
        if key == "active_workspace":
            continue
        if any(key == prefix or key.startswith(prefix) for prefix in _AGENT_WIDGET_PREFIXES):
            _delete(state, key)


def _clear_agent_state(state: Any) -> None:
    for key in (
        "mentor_result",
        "mentor_pending_intent",
        "mentor_proposal",
        "mentor_proposal_error",
        "mentor_images",
    ):
        _set(state, key, None)
    _set(state, "mentor_action_history", [])
    clear_agent_widget_state(state)


def archive_current_chat(
    state: Any,
    path: str | Path = DEFAULT_HISTORY_PATH,
) -> dict[str, Any] | None:
    """Save the current conversation, reusing its chat id when it already exists."""

    result = _get(state, "mentor_result")
    if not isinstance(result, dict):
        return None

    chat_id = _get(state, "mentor_chat_id") or uuid.uuid4().hex
    stored_history = _get(state, "mentor_chat_history")
    history = list(stored_history) if isinstance(stored_history, list) else load_chat_history(path)
    existing = next((entry for entry in history if entry.get("id") == chat_id), None)

    entry = build_chat_entry(
        result,
        _get(state, "mentor_proposal"),
        _get(state, "mentor_action_history"),
        _get(state, "mentor_images"),
        chat_id=chat_id,
        created_at=existing.get("created_at") if existing else None,
    )
    history = upsert_chat_entry(history, entry)

    _set(state, "mentor_chat_history", history)
    _set(state, "mentor_chat_id", chat_id)
    save_chat_history(history, path)
    return entry


def start_new_chat(
    state: Any,
    path: str | Path = DEFAULT_HISTORY_PATH,
) -> dict[str, Any] | None:
    """Archive the current conversation, then clear the workspace for a new one."""

    archived = archive_current_chat(state, path)
    _clear_agent_state(state)
    _set(state, "mentor_chat_id", uuid.uuid4().hex)
    return archived


def restore_chat(
    state: Any,
    chat_id: str,
    path: str | Path = DEFAULT_HISTORY_PATH,
) -> bool:
    """Restore one archived conversation and make it the current chat."""

    stored_history = _get(state, "mentor_chat_history")
    history = list(stored_history) if isinstance(stored_history, list) else load_chat_history(path)
    entry = next((item for item in history if item.get("id") == chat_id), None)
    if entry is None:
        return False

    current_result = _get(state, "mentor_result")
    current_id = _get(state, "mentor_chat_id")
    if isinstance(current_result, dict) and current_id != chat_id:
        archive_current_chat(state, path)
        stored_history = _get(state, "mentor_chat_history")
        if isinstance(stored_history, list):
            history = list(stored_history)

    clear_agent_widget_state(state)

    result = entry.get("result")
    if not isinstance(result, dict):
        result = {
            "id": entry["id"],
            "request": entry.get("request", ""),
            "confirmed_intent": entry.get("confirmed_intent", ""),
            "task_type": entry.get("task_type", "answer"),
            "answer": entry.get("answer_preview", ""),
            "answer_error": "",
            "answer_source": "Archived conversation",
            "proposal_error": "",
            "image_subject": "",
        }

    _set(state, "mentor_result", copy.deepcopy(result))
    _set(state, "mentor_proposal", copy.deepcopy(entry.get("proposal")))
    _set(state, "mentor_images", copy.deepcopy(entry.get("images") or []))
    _set(state, "mentor_action_history", copy.deepcopy(entry.get("action_history") or []))
    _set(state, "mentor_pending_intent", None)
    _set(state, "mentor_proposal_error", None)
    _set(state, "mentor_chat_id", chat_id)
    _set(state, "mentor_chat_history", history)
    return True


def clear_chat_history(
    state: Any,
    path: str | Path = DEFAULT_HISTORY_PATH,
) -> None:
    _set(state, "mentor_chat_history", [])
    clear_chat_history_file(path)
