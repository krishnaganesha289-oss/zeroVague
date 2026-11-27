"""zeroVague engine: ambiguity detection, preference memory, and response generation.

Design goals:
- Modular AI logic: LLM access is isolated behind a small client interface so
  future problem-statement modules can reuse or replace components.
- Safety-first ambiguity handling: the engine reports ambiguity and suggestions;
  the UI is responsible for requiring explicit user confirmation.
- Graceful failure: API failures, missing keys, and invalid model responses are
  returned as structured errors instead of raising uncaught exceptions.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol


# -----------------------------
# Data models
# -----------------------------


@dataclass
class Interpretation:
    """A possible meaning for an ambiguous prompt."""

    id: str
    label: str
    description: str
    rewritten_prompt: str


@dataclass
class SuggestedPreference:
    """Optional preference hint. It must never replace user confirmation."""

    interpretation_id: str
    label: str
    reason: str
    confidence: float


@dataclass
class AmbiguityResult:
    """Structured result returned to the UI/evaluation layer."""

    is_ambiguous: bool
    original_prompt: str
    literal_meaning: str
    confusing_words: List[str]
    interpretations: List[Interpretation]
    suggested_preference: Optional[SuggestedPreference]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data


# -----------------------------
# LLM client abstraction
# -----------------------------


class LLMClient(Protocol):
    """Minimal interface for chat-completion style LLM clients.

    Keeping this narrow makes it easy to add other providers or mock clients
    for tests/evaluation without changing business logic.
    """

    def complete(self, messages: List[Dict[str, str]], *, temperature: float = 0.2) -> str:
        ...


class OpenAICompatibleClient:
    """OpenAI-compatible client wrapper.

    Works with OpenAI, Groq, Gemini OpenAI endpoints, or local compatible servers
    by configuring environment variables:
    - OPENAI_API_KEY (required for real calls)
    - OPENAI_BASE_URL (optional)
    - MODEL_NAME (optional, default: gpt-4o-mini)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.model = model or os.getenv("MODEL_NAME", "gpt-4o-mini")
        self._client = None

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.is_configured():
            raise RuntimeError(
                "Missing API key. Set OPENAI_API_KEY in your environment or .env file."
            )
        try:
            from openai import OpenAI  # Imported lazily for modularity/testability.
        except Exception as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(f"OpenAI SDK is unavailable: {exc}") from exc

        kwargs: Dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def complete(self, messages: List[Dict[str, str]], *, temperature: float = 0.2) -> str:
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise RuntimeError("Model returned an empty response.")
        return content


# -----------------------------
# Preference storage
# -----------------------------


class PreferenceStore:
    """Simple JSON-backed preference memory.

    Preferences are stored as optional suggestions. The UI must still ask the
    user to confirm intent before executing an ambiguous prompt.
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or Path(__file__).with_name("user_prefs.json")

    def _default_state(self) -> Dict[str, Any]:
        return {"users": {}, "updated_at": None}

    def load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return self._default_state()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "users" not in data:
                return self._default_state()
            return data
        except Exception:
            # Corrupt preference files should not crash the app; reset safely.
            return self._default_state()

    def save(self, data: Dict[str, Any]) -> None:
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def clear_user(self, user_id: str) -> None:
        data = self.load()
        users = data.setdefault("users", {})
        if user_id in users:
            del users[user_id]
            self.save(data)

    def clear_all(self) -> None:
        self.save(self._default_state())

    def record_choice(self, user_id: str, ambiguity_key: str, interpretation_id: str, label: str) -> None:
        data = self.load()
        users = data.setdefault("users", {})
        user = users.setdefault(user_id, {"ambiguity_patterns": {}, "history": []})
        patterns = user.setdefault("ambiguity_patterns", {})
        pattern = patterns.setdefault(ambiguity_key, {"counts": {}, "labels": {}, "total": 0})
        counts = pattern.setdefault("counts", {})
        labels = pattern.setdefault("labels", {})
        counts[interpretation_id] = int(counts.get(interpretation_id, 0)) + 1
        labels[interpretation_id] = label
        pattern["total"] = int(pattern.get("total", 0)) + 1
        history = user.setdefault("history", [])
        history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "ambiguity_key": ambiguity_key,
                "interpretation_id": interpretation_id,
                "label": label,
            }
        )
        # Keep history bounded for a lightweight prototype.
        user["history"] = history[-100:]
        self.save(data)

    def get_suggestion(self, user_id: str, ambiguity_key: str) -> Optional[SuggestedPreference]:
        data = self.load()
        pattern = (
            data.get("users", {})
            .get(user_id, {})
            .get("ambiguity_patterns", {})
            .get(ambiguity_key)
        )
        if not pattern:
            return None
        counts = pattern.get("counts", {})
        total = int(pattern.get("total", 0))
        if not counts or total < 2:
            # Require at least some history before suggesting; avoids noisy hints.
            return None
        interpretation_id, count = max(counts.items(), key=lambda kv: int(kv[1]))
        confidence = int(count) / total if total else 0.0
        if confidence < 0.6:
            return None
        label = pattern.get("labels", {}).get(interpretation_id, interpretation_id)
        return SuggestedPreference(
            interpretation_id=interpretation_id,
            label=label,
            reason=f"You chose '{label}' in {count}/{total} similar past cases.",
            confidence=round(confidence, 2),
        )


# -----------------------------
# Core engine
# -----------------------------



AMBIGUITY_SCHEMA_INSTRUCTIONS = """Return ONLY valid JSON with this exact shape:
{
  "is_ambiguous": boolean,
  "literal_meaning": "string",
  "confusing_words": ["string"],
  "interpretations": [
    {
      "id": "short_stable_id",
      "label": "short label",
      "description": "what the user might mean",
      "rewritten_prompt": "clear prompt reflecting only this interpretation"
    }
  ]
}

Rules:
- If ambiguous, provide 2-4 genuinely distinct interpretations.
- Never combine different possible intentions into one interpretation.
- Each rewritten_prompt must preserve the exact action represented by its interpretation.
- Do not replace rearranging with editing, switching with rearranging, or assigning with editing.
- Use the user's supplied context when generating interpretations.
- If context is insufficient, keep interpretations general but distinct.
- If clear, set is_ambiguous=false, confusing_words=[], interpretations=[].
- literal_meaning should explain the most literal/default reading.
- confusing_words must come from the original prompt.
- Do not assume missing details or invent user intentions.
- Do not include markdown fences or extra text."""



class AmbiguityFirewallEngine:
    """Main engine used by the Streamlit app and evaluation scripts."""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        preference_store: Optional[PreferenceStore] = None,
    ) -> None:
        self.llm = llm_client or OpenAICompatibleClient()
        self.preferences = preference_store or PreferenceStore()

    @staticmethod
    def make_ambiguity_key(prompt: str, confusing_words: List[str]) -> str:
        """Create a stable key for preference lookup.

        We use confusing words when available, otherwise normalized prompt text.
        This keeps memory lightweight and avoids storing full prompt semantics as
        the only key.
        """
        if confusing_words:
            base = " ".join(sorted({w.strip().lower() for w in confusing_words if w.strip()}))
        else:
            base = prompt.lower()
        base = re.sub(r"[^a-z0-9\s]", " ", base)
        base = re.sub(r"\s+", " ", base).strip()
        return base[:120] or "unknown"

    def detect_ambiguity(self, prompt: str, user_id: str = "default") -> AmbiguityResult:
        prompt = (prompt or "").strip()
        if not prompt:
            return AmbiguityResult(
                is_ambiguous=False,
                original_prompt="",
                literal_meaning="Empty prompt.",
                confusing_words=[],
                interpretations=[],
                suggested_preference=None,
                error="Prompt is empty. Please enter a prompt.",
            )

        try:
            raw = self.llm.complete(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an ambiguity detection firewall for LLM prompts. "
                            "Identify ambiguity before execution and be conservative: "
                            "if user intent is unclear, mark it ambiguous. "
                            + AMBIGUITY_SCHEMA_INSTRUCTIONS
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            parsed = self._parse_json_response(raw)
            result = self._normalize_result(prompt, parsed)

            # Preferences are suggestions only; never auto-execute ambiguous prompts.
            if result.is_ambiguous:
                key = self.make_ambiguity_key(prompt, result.confusing_words)
                result.suggested_preference = self.preferences.get_suggestion(user_id, key)
            return result
        except Exception as exc:
            return AmbiguityResult(
                is_ambiguous=False,
                original_prompt=prompt,
                literal_meaning="Unable to analyze ambiguity due to an error.",
                confusing_words=[],
                interpretations=[],
                suggested_preference=None,
                error=f"Ambiguity detection failed: {exc}",
            )

    def generate_final_answer(self, resolved_prompt: str) -> Dict[str, str]:
        """Generate the final answer after the user confirms intent."""
        resolved_prompt = (resolved_prompt or "").strip()
        if not resolved_prompt:
            return {"ok": "false", "error": "Resolved prompt is empty.", "answer": ""}
        try:
            answer = self.llm.complete(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful assistant. The user has clarified their intent. "
                            "Answer the clarified prompt accurately and clearly."
                        ),
                    },
                    {"role": "user", "content": resolved_prompt},
                ],
                temperature=0.2,
            )
            return {"ok": "true", "error": "", "answer": answer.strip()}
        except Exception as exc:
            return {"ok": "false", "error": f"Answer generation failed: {exc}", "answer": ""}

    def update_user_preference(self, user_id: str, original_prompt: str, confusing_words: List[str], interpretation: Interpretation) -> None:
        key = self.make_ambiguity_key(original_prompt, confusing_words)
        self.preferences.record_choice(user_id, key, interpretation.id, interpretation.label)

    def clear_preferences(self, user_id: Optional[str] = None) -> None:
        if user_id:
            self.preferences.clear_user(user_id)
        else:
            self.preferences.clear_all()

    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract JSON from model output, tolerating accidental fences/text."""
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)
        # Fast path: already JSON.
        if text.startswith("{") and text.endswith("}"):
            return text
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("No JSON object found in model response.")
        return match.group(0)

    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        json_text = self._extract_json(text)
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON from model: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Model JSON must be an object.")
        return parsed

    def _normalize_result(self, prompt: str, parsed: Dict[str, Any]) -> AmbiguityResult:
        is_ambiguous = bool(parsed.get("is_ambiguous", False))
        literal_meaning = str(parsed.get("literal_meaning") or "Literal meaning unavailable.").strip()

        confusing_words_raw = parsed.get("confusing_words", [])
        confusing_words: List[str] = []
        if isinstance(confusing_words_raw, list):
            for word in confusing_words_raw:
                if isinstance(word, str) and word.strip():
                    confusing_words.append(word.strip())

        interpretations: List[Interpretation] = []
        raw_interps = parsed.get("interpretations", [])
        if isinstance(raw_interps, list):
            for idx, item in enumerate(raw_interps, start=1):
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label") or f"Interpretation {idx}").strip()
                description = str(item.get("description") or label).strip()
                rewritten = str(item.get("rewritten_prompt") or "").strip()
                interp_id = str(item.get("id") or f"option_{idx}").strip()
                interp_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", interp_id).lower() or f"option_{idx}"
                if not rewritten:
                    # Fallback keeps the system functional even with imperfect model output.
                    rewritten = f"{prompt}\n\nClarified intent: {label}. {description}"
                interpretations.append(
                    Interpretation(
                        id=interp_id,
                        label=label,
                        description=description,
                        rewritten_prompt=rewritten,
                    )
                )

        # Enforce schema expectations.
        if is_ambiguous:
            if len(interpretations) < 2:
                # Invalid ambiguous response: treat as error to avoid unsafe guessing.
                raise ValueError("Ambiguous response must include at least 2 interpretations.")
            interpretations = interpretations[:4]
        else:
            interpretations = []
            confusing_words = []

        return AmbiguityResult(
            is_ambiguous=is_ambiguous,
            original_prompt=prompt,
            literal_meaning=literal_meaning,
            confusing_words=confusing_words,
            interpretations=interpretations,
            suggested_preference=None,
        )
