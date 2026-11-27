"""
app.py — zeroVague's Streamlit interface.

Skin: a ChatGPT-style, minimalist dark chat. No gradients, no glow: neutral
grays, white accents, a narrow reading column, and the composer where a chat
app expects it. The product logic is unchanged — detection still happens before
generation, ambiguous prompts are intercepted, habits auto-resolve visibly.

UX contract
-----------
1. User types a request (or clicks a demo preset).
2. engine.detect_ambiguity() screens it BEFORE any answer is generated.
3. Clear prompt  -> answer immediately.
   Ambiguous     -> highlight the ambiguous words, offer 2-3 one-click
                    interpretations plus "let me type", and execute nothing
                    until the user decides.
   Known habit   -> auto-resolve, but keep a visible "Assumed ..." note with a
                    Change button so the assumption is never invisible.
4. Every interception feeds the sidebar dashboard (tokens/compute saved).

State discipline
----------------
Streamlit reruns the whole script on every click, so the pending interception
and chat history live in st.session_state. Buttons render from that state, not
from local variables, which is why they survive reruns.
"""

from __future__ import annotations

import html
import json
import uuid
from typing import Any

import streamlit as st

import engine

# ---------------------------------------------------------------------------
# Page + constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="zeroVague",
    page_icon=":material/security:",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEMO_CAMPUS = "I want to change my section."
DEMO_SUPPLY = "Allocate the remaining stock."

SUGGESTIONS = {
    "Change my section": DEMO_CAMPUS,
    "Allocate the remaining stock": DEMO_SUPPLY,
    "Send it to the team": "Send it to the team.",
}

PROVIDER_LABELS = {
    "auto": "Auto-detect (key / env)",
    "openai": "OpenAI",
    "groq": "Groq",
    "gemini": "Gemini",
    "custom": "Custom OpenAI-compatible",
}

LIVE_ERROR_TIP = (
    "Tip: OpenAI requires pre-funded billing credits. For a free alternative, "
    "get a Gemini key at [aistudio.google.com](https://aistudio.google.com) and "
    "paste it in the sidebar. It will auto-detect and route instantly."
)


# ---------------------------------------------------------------------------
# Session state (initialised once, in one place)
# ---------------------------------------------------------------------------
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("messages", [])
    ss.setdefault("pending", None)
    ss.setdefault("clarify_open", False)
    ss.setdefault("queued_prompt", None)
    ss.setdefault(
        "metrics",
        {
            "prompts": 0,
            "interceptions": 0,
            "auto_resolved": 0,
            "tokens_saved": 0,
            "ms_saved": 0.0,
        },
    )
    ss.setdefault("user_id", "judge_demo")
    ss.setdefault("provider", "auto")
    ss.setdefault("api_key", "")
    ss.setdefault("base_url", "")
    ss.setdefault("model", "")
    ss.setdefault("fast_gate", True)


@st.cache_resource(show_spinner=False, max_entries=8)
def _build_client(provider: str, api_key: str, base_url: str, model: str) -> engine.LLMClient:
    """One client per settings combination. Never persisted to disk."""
    return engine.LLMClient(
        provider=provider,
        api_key=api_key or None,
        base_url=base_url or None,
        model=model or None,
    )


def get_client() -> engine.LLMClient:
    ss = st.session_state
    # The sidebar's API key is a cache-key component: editing it rebuilds the
    # client on the next rerun. A blank key lets engine.resolve_credentials()
    # fall back to .env, and if that is absent the engine stays offline.
    return _build_client(ss.provider, ss.api_key, ss.base_url, ss.model)


# ---------------------------------------------------------------------------
# Visual layer — a small amount of CSS for things Streamlit has no element for
# ---------------------------------------------------------------------------
def inject_css() -> None:
    """ChatGPT-like chrome: a narrow reading column, quiet buttons, gray chat input.

    Colours/fonts/radii that Streamlit can theme natively live in
    .streamlit/config.toml. This block only handles layout and the custom
    zeroVague pieces (heatmap, rewrite card, native chat bubbles, metrics).
    """
    st.html(
        """
<style>
  /* ---- app chrome -------------------------------------------------- */
  /* Minimal slate: no Streamlit header, toolbar or footer. The header is
     restored only while the sidebar is collapsed so the re-open control
     stays reachable. */
  [data-testid="stHeader"] { display: none; }
  body:has([data-testid="stSidebar"][data-collapsed="true"]) [data-testid="stHeader"] {
    display: flex;
    background: transparent;
  }
  footer, [data-testid="stFooter"] { visibility: hidden; }
  [data-testid="stAppDeployButton"] { display: none; }
  [data-testid="stMainBlockContainer"] {
    max-width: 800px;
    margin: 0 auto;
    padding-top: 1.4rem;
    padding-bottom: 7rem;
  }
  [data-testid="stSidebar"] { border-right: 1px solid #262626; }
  [data-testid="stSidebarUserContent"] { padding-top: 1rem; }

  /* ---- buttons ------------------------------------------------------ */
  [data-testid="stBaseButton-secondary"] {
    background: #2F2F2F; border: 1px solid #3F3F3F; color: #ECECEC;
    border-radius: 10px; font-weight: 500;
  }
  [data-testid="stBaseButton-secondary"]:hover {
    background: #3A3A3A; border-color: #4A4A4A; color: #FFFFFF;
  }
  [data-testid="stBaseButton-primary"] {
    background: #FFFFFF; border: 1px solid #FFFFFF; color: #171717;
    border-radius: 10px; font-weight: 600;
  }
  [data-testid="stBaseButton-primary"]:hover {
    background: #E8E8E8; border-color: #E8E8E8; color: #171717;
  }
  [data-testid="stBaseButton-tertiary"] { color: #C9C9C9; border-radius: 10px; }
  [data-testid="stBaseButton-tertiary"]:hover { background: #242424; color: #FFFFFF; }
  [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] { justify-content: flex-start; }

  /* ---- sidebar ------------------------------------------------------ */
  .zv-brand { display: flex; align-items: center; gap: .6rem; padding: .1rem 0 .9rem; }
  .zv-brand-mark {
    width: 26px; height: 26px; border-radius: 8px; background: #FFFFFF;
    color: #171717; display: grid; place-items: center;
    font-size: 11px; font-weight: 800; letter-spacing: -.02em;
  }
  .zv-brand-name { font-size: .95rem; font-weight: 600; color: #ECECEC; letter-spacing: -.01em; }
  .zv-mode { display: inline-flex; align-items: center; gap: .45rem; font-size: .72rem; color: #9B9B9B; }
  .zv-dot { width: 6px; height: 6px; border-radius: 50%; background: #8E8E8E; }
  .zv-dot.live { background: #4ADE80; }
  .zv-section-label {
    font-size: .68rem; font-weight: 600; letter-spacing: .09em;
    text-transform: uppercase; color: #8E8E8E; margin: 1.2rem 0 .35rem;
  }
  [data-testid="stSidebar"] [data-testid="stMetric"] { padding: .1rem 0; }
  [data-testid="stSidebar"] [data-testid="stMetricValue"] { font-size: 1.35rem; color: #ECECEC; }
  [data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #9B9B9B; font-size: .72rem; }
  .zv-fine { color: #7A7A7A; font-size: .68rem; line-height: 1.55; margin-top: .5rem; }

  /* ---- top bar + empty state --------------------------------------- */
  .zv-topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 1rem;
    padding: 0 0 .55rem; border-bottom: 1px solid #2C2C2C; margin-bottom: 1.1rem;
  }
  .zv-topbar-title { font-size: .82rem; font-weight: 600; color: #ECECEC; letter-spacing: -.01em; }
  .zv-topbar-sub { font-size: .72rem; color: #8E8E8E; }
  .zv-empty { text-align: center; margin: 13vh 0 2.2rem; }
  .zv-empty h1 {
    font-size: 1.9rem; font-weight: 600; letter-spacing: -.02em;
    color: #ECECEC; margin: 0 0 .55rem; line-height: 1.2;
  }
  .zv-empty p { color: #9B9B9B; font-size: .9rem; margin: 0; }

  /* ---- chat (native st.chat_message) -------------------------------- */
  [data-testid="stChatMessage"] {
    background: transparent;
    border: none;
    padding: .35rem 0;
    gap: .7rem;
  }
  [data-testid="stChatMessageContent"] { padding: 0; }
  [data-testid="stChatMessage"] p { margin-bottom: .55rem; }
  /* User turns keep the native chat_message element but render as a quiet
     right-aligned gray bubble, the way a familiar chat app does. */
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: #2F2F2F;
    border-radius: 18px;
    padding: .55rem .95rem;
    margin: 1.1rem 0 .2rem auto;
    max-width: 78%;
    width: fit-content;
  }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageAvatarUser"] {
    display: none;
  }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p { margin: 0; }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) .zv-heatmap {
    font-size: .95rem;
  }
  /* Assistant avatar: a quiet white monogram-style disc, like a chat brand. */
  [data-testid="stChatMessageAvatarCustom"] {
    width: 28px; height: 28px; border-radius: 50%;
    background: #FFFFFF; color: #171717;
    display: flex; align-items: center; justify-content: center;
  }
  [data-testid="stChatMessageAvatarCustom"] svg { color: #171717; }

  /* ---- ambiguity visuals ------------------------------------------- */
  .zv-heatmap { color: #ECECEC; font-size: 1rem; line-height: 1.65; }
  .zv-mark {
    background: rgba(245, 179, 1, .18); color: #FFD666;
    border-radius: 4px; padding: .02em .28em; font-weight: 600;
    box-shadow: inset 0 -1px 0 rgba(245, 179, 1, .65);
  }
  .zv-chip-row { display: flex; flex-wrap: wrap; gap: .3rem; margin: .45rem 0 .1rem; }
  .zv-chip {
    font-size: .68rem; color: #BDBDBD; border: 1px solid #3F3F3F;
    background: #262626; padding: .14rem .5rem; border-radius: 999px;
  }
  .zv-rewrite {
    border: 1px solid #3A3A3A; background: #262626; border-radius: 12px;
    padding: .8rem .95rem; margin: .4rem 0 .9rem;
  }
  .zv-rewrite-label {
    font-size: .63rem; letter-spacing: .1em; text-transform: uppercase;
    color: #9B9B9B; font-weight: 600; margin-bottom: .35rem;
  }
  .zv-rw-prompt { color: #8E8E8E; font-size: .83rem; text-decoration: line-through; }
  .zv-rw-option { color: #ECECEC; font-size: .93rem; font-weight: 500; margin-top: .3rem; line-height: 1.5; }
  .zv-rw-arrow { color: #BDBDBD; margin-right: .4rem; }
  .zv-eyebrow {
    font-size: .63rem; font-weight: 600; letter-spacing: .1em;
    text-transform: uppercase; color: #9B9B9B; margin-bottom: .1rem;
  }
  .st-key-pending_card { border: 1px solid #3A3A3A; border-radius: 16px; background: #242424; }
  /* Disambiguation choices are minimal outline pills, not filled buttons. */
  .st-key-pending_card [data-testid="stBaseButton-secondary"] {
    background: transparent;
    border: 1px solid #4A4A4A;
    border-radius: 999px;
    color: #ECECEC;
    justify-content: flex-start;
    padding: .5rem 1rem;
    text-align: left;
  }
  .st-key-pending_card [data-testid="stBaseButton-secondary"]:hover {
    background: #2F2F2F;
    border-color: #6A6A6A;
    color: #FFFFFF;
  }

  /* ---- composer ----------------------------------------------------- */
  [data-testid="stChatInput"] {
    border-radius: 24px; background: #2F2F2F; border: 1px solid #3F3F3F;
  }
  [data-testid="stChatInput"] textarea { background: transparent; color: #ECECEC; }
  [data-testid="stChatInput"] button { border-radius: 50%; }
  [data-testid="stBottom"] { background: #212121; }
  [data-testid="stBottom"] > div { background: transparent; }
  [data-testid="stBottomBlockContainer"] { max-width: 800px; margin: 0 auto; }

  /* ---- suggestion pills --------------------------------------------- */
  /* Keep Streamlit's native selected state (white on dark, from
     primaryColor); only soften the shape and centre the chip row. */
  [data-testid="stPills"] button, [data-testid="stButtonGroup"] button {
    border-radius: 999px;
  }
  [data-testid="stButtonGroup"] { justify-content: center; flex-wrap: wrap; }

  /* ---- inputs -------------------------------------------------------- */
  [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea { border-radius: 10px; }
</style>
"""
    )


def _shorten(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def brand_html() -> str:
    return (
        '<div class="zv-brand">'
        '<div class="zv-brand-mark">zv</div>'
        '<div class="zv-brand-name">zeroVague</div>'
        "</div>"
    )


def top_bar() -> None:
    st.html(
        '<div class="zv-topbar">'
        '<span class="zv-topbar-title">zeroVague</span>'
        '<span class="zv-topbar-sub">Ambiguity firewall</span>'
        "</div>"
    )


def chips_html(words: list[str]) -> str:
    chips = "".join(f'<span class="zv-chip">{html.escape(str(word))}</span>' for word in words)
    return f'<div class="zv-chip-row">{chips}</div>'


def rewrite_card(prompt: str, option: str) -> str:
    return (
        '<div class="zv-rewrite">'
        '<div class="zv-rewrite-label">Rewritten intent</div>'
        f'<div class="zv-rw-prompt">{html.escape(prompt)}</div>'
        f'<div class="zv-rw-option"><span class="zv-rw-arrow">→</span>{html.escape(option)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Core interaction logic (unchanged behaviour)
# ---------------------------------------------------------------------------
def discard_pending() -> None:
    """Drop an unanswered interception without leaving an orphan user bubble."""
    ss = st.session_state
    pending = ss.pending
    if not pending:
        return
    ss.pending = None
    ss.clarify_open = False
    if (
        ss.messages
        and ss.messages[-1].get("role") == "user"
        and ss.messages[-1].get("content") == pending.get("prompt")
    ):
        ss.messages.pop()


def start_prompt(prompt: str) -> None:
    """Screen a new prompt, then either intercept or answer it."""
    prompt = (prompt or "").strip()
    if not prompt:
        return

    ss = st.session_state
    discard_pending()
    ss.messages.append({"role": "user", "content": prompt, "words": []})
    ss.metrics["prompts"] += 1

    client = get_client()
    try:
        with st.spinner("Checking your intent…"):
            detection = engine.detect_ambiguity(
                prompt,
                ss.user_id,
                client=client,
                allow_llm=True,
                fast_gate=ss.fast_gate,
            )
    except engine.LiveAPIError as exc:
        # Keep the local rule-engine choices available, but persist the exact
        # provider failure so the pending card can show why live mode broke.
        detection = engine.analyze_offline(prompt)
        detection["_meta"]["source"] = "local-fallback"
        detection["_meta"]["error"] = str(exc)
        detection["_meta"]["live_error"] = str(exc)
    except Exception as exc:  # last-resort guard: never crash a live demo
        detection = engine.analyze_offline(prompt)
        detection["_meta"]["source"] = "local-fallback"
        detection["_meta"]["error"] = f"{type(exc).__name__}: {exc}"

    ss.messages[-1]["words"] = (
        detection.get("confusing_words", []) if detection.get("is_ambiguous") else []
    )

    if not detection.get("is_ambiguous"):
        resolve(prompt, None, detection, source="direct")
        return

    assumed = detection.get("assumed_preference")
    if assumed:
        # Smart defaulting: answer instantly, but keep the assumption visible
        # and reversible (the note in render_messages has a Change button).
        resolve(prompt, assumed, detection, auto=True, source="auto")
    else:
        ss.pending = {
            "id": uuid.uuid4().hex[:8],
            "prompt": prompt,
            "det": detection,
        }
        ss.clarify_open = False


def resolve(
    prompt: str,
    option: str | None,
    detection: dict[str, Any],
    *,
    auto: bool = False,
    source: str = "button",
) -> None:
    """Generate the final answer for a resolved (or already-clear) prompt."""
    ss = st.session_state
    client = get_client()

    rewritten = engine.build_rewritten_prompt(prompt, option)
    try:
        with st.spinner("Thinking…"):
            result = engine.generate_final_answer(
                rewritten,
                client=client,
                original_prompt=prompt,
                clarification=option,
            )
    except engine.LiveAPIError as exc:
        # The key/provider is configured but rejected the request (quota, bad
        # key, rate limit...). Keep a usable offline answer, but remember the
        # exact message so the assistant bubble can explain it.
        result = {
            "text": engine._offline_answer(prompt, option),  # noqa: SLF001 - documented demo fallback
            "source": "offline",
            "model": "local-demo-engine",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": 0.0,
            "error": str(exc),
            "live_error": str(exc),
        }
    except Exception as exc:  # engine already guards, this is belt-and-braces
        result = {
            "text": engine._offline_answer(prompt, option),  # noqa: SLF001 - documented demo fallback
            "source": "offline",
            "model": "local-demo-engine",
            "usage": {"total_tokens": 0},
            "latency_ms": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }

    if option:
        # Record only explicit choices; auto-resolutions must not reinforce
        # themselves or the system could cement a wrong default forever.
        if source in {"button", "typed"}:
            try:
                engine.update_user_preference(
                    ss.user_id,
                    option,
                    prompt=prompt,
                    confusing_word=(detection.get("confusing_words") or [""])[0],
                    source=source,
                )
            except Exception:
                pass  # never lose an answer because the JSON file was busy

        savings = engine.estimate_savings(prompt, option, result.get("usage"), auto=auto)
        ss.metrics["interceptions"] += 1
        ss.metrics["tokens_saved"] += savings["tokens"]
        ss.metrics["ms_saved"] += savings["ms"]
        if auto:
            ss.metrics["auto_resolved"] += 1

        user_index = next(
            (
                index
                for index in range(len(ss.messages) - 1, -1, -1)
                if ss.messages[index].get("role") == "user"
            ),
            None,
        )
        if auto:
            ss.messages.append(
                {
                    "role": "assumed",
                    "prompt": prompt,
                    "option": option,
                    "det": detection,
                    "user_index": user_index,
                }
            )
        else:
            ss.messages.append({"role": "rewrite", "prompt": prompt, "option": option})

    ss.messages.append(
        {
            "role": "assistant",
            "content": result["text"],
            "meta": {
                "source": result.get("source"),
                "model": result.get("model"),
                "usage": result.get("usage") or {},
                "latency_ms": result.get("latency_ms", 0.0),
                "error": result.get("error"),
                "live_error": result.get("live_error"),
                "det": detection,
                "option": option,
                "auto": auto,
                "rewritten": rewritten,
            },
        }
    )
    ss.pending = None
    ss.clarify_open = False


def reset_conversation() -> None:
    ss = st.session_state
    ss.messages = []
    ss.pending = None
    ss.clarify_open = False
    ss.queued_prompt = None
    ss.metrics = {
        "prompts": 0,
        "interceptions": 0,
        "auto_resolved": 0,
        "tokens_saved": 0,
        "ms_saved": 0.0,
    }
    # The pills widget is rendered later in the script, so clearing its key here
    # is safe and prevents a stale selection from re-firing after a reset.
    if "suggestions" in ss:
        del ss["suggestions"]
    engine.reset_stats()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_live_api_error(message: str) -> None:
    """Show the provider's exact rejection plus a one-click recovery path."""
    st.error(f"API Connection Failed: {message}", icon=":material/error:")
    st.info(LIVE_ERROR_TIP, icon=":material/lightbulb:")


def render_detection_details(detection: dict[str, Any]) -> None:
    """The explainability panel: confidence, source and the raw JSON contract."""
    meta = detection.get("_meta") or {}
    confidence = float(meta.get("confidence") or 0.0)
    st.progress(min(1.0, max(0.0, confidence)), text=f"Confidence {confidence:.0%}")
    st.caption(
        f"Source: `{meta.get('source', 'unknown')}` · "
        f"{float(meta.get('latency_ms') or 0):.1f} ms · "
        f"{int(meta.get('tokens') or 0)} detector tokens"
    )
    reasoning = meta.get("reasoning")
    if reasoning:
        st.markdown(str(reasoning))
    preference = meta.get("preference")
    if preference:
        st.markdown(
            f"Habit evidence: **{preference.get('support', 0)}** matching choice(s), "
            f"similarity **{float(preference.get('score') or 0):.2f}**."
        )
    contract = {
        key: detection.get(key)
        for key in ("is_ambiguous", "confusing_words", "options", "assumed_preference")
    }
    st.code(json.dumps(contract, indent=2, ensure_ascii=False), language="json")
    live_error = meta.get("live_error")
    if live_error:
        st.caption(f"Provider error: {live_error}")
    elif meta.get("error"):
        st.error(
            "Live model call failed — using the local demo engine instead. "
            "Check your API key or rate limit.",
            icon=":material/error:",
        )
        st.caption(f"Details: {meta['error']}")


def render_user_message(message: dict[str, Any]) -> None:
    """Native user chat bubble; ambiguous prompts carry the amber heatmap."""
    words = message.get("words") or []
    prompt = message.get("content", "")
    # No custom avatar here: the default `stChatMessageAvatarUser` marker is
    # what the CSS uses to right-align and shape the native bubble.
    with st.chat_message("user"):
        if words:
            st.html(engine.highlight_prompt(prompt, words))
            st.caption("Ambiguity detected")
        else:
            st.markdown(prompt)


def render_assistant_message(message: dict[str, Any]) -> None:
    """Native assistant chat message with provenance and the prompt tutor."""
    meta = message.get("meta") or {}
    detection = meta.get("det") or {}

    with st.chat_message("assistant", avatar=":material/security:"):
        st.markdown(message["content"])

        usage = meta.get("usage") or {}
        provenance = []
        if meta.get("source") == "llm":
            provenance.append(f"Live · {meta.get('model')}")
        elif meta.get("error"):
            provenance.append("Offline fallback · live call failed")
        else:
            provenance.append("Demo engine · add a key for live answers")
        if usage.get("total_tokens"):
            provenance.append(f"{int(usage['total_tokens']):,} tokens")
        latency = float(meta.get("latency_ms") or 0)
        if latency:
            provenance.append(f"{latency / 1000:.1f} s")
        if meta.get("option"):
            provenance.append("clarified" if not meta.get("auto") else "auto-resolved")
        st.caption(" · ".join(provenance))

        live_error = meta.get("live_error")
        if live_error:
            render_live_api_error(live_error)
        elif meta.get("error"):
            st.error(
                "Live model call failed — showing the local demo answer instead. "
                "Check your API key or rate limit.",
                icon=":material/error:",
            )

        rewritten = meta.get("rewritten")
        if meta.get("option") and rewritten:
            with st.expander("💡 View Perfected Prompt"):
                st.code(rewritten, language="text")

        if detection:
            with st.expander("Detection details", icon=":material/search:"):
                render_detection_details(detection)


def render_assumed_banner(message: dict[str, Any], index: int) -> None:
    note_col, action_col = st.columns([0.8, 0.2], vertical_alignment="center")
    with note_col:
        st.info(
            f"Assumed **{message['option']}** based on history. "
            "Click **Change** to pick a different meaning.",
            icon=":material/history:",
        )
    with action_col:
        if st.button(
            "Change",
            key=f"change_assumed_{index}",
            icon=":material/edit:",
            width="stretch",
        ):
            # The auto-resolution is being rejected, so remove its dashboard
            # credit before reopening the choices. Transparency > big numbers.
            metrics = st.session_state.metrics
            metrics["interceptions"] = max(0, metrics["interceptions"] - 1)
            metrics["auto_resolved"] = max(0, metrics["auto_resolved"] - 1)
            metrics["tokens_saved"] = max(0, metrics["tokens_saved"] - engine.NET_SAVED_TOKENS)
            metrics["ms_saved"] = max(0.0, metrics["ms_saved"] - engine.SECONDS_PER_LOOP * 1000)

            det = dict(message.get("det") or {})
            det["assumed_preference"] = None
            det["is_ambiguous"] = True
            user_index = message.get("user_index")
            if user_index is None:
                user_index = max(0, index - 1)
            st.session_state.messages = st.session_state.messages[: int(user_index) + 1]
            st.session_state.pending = {
                "id": uuid.uuid4().hex[:8],
                "prompt": message.get("prompt", ""),
                "det": det,
            }
            st.session_state.clarify_open = False
            st.rerun()


def render_messages() -> None:
    messages = list(st.session_state.messages)
    if not messages:
        return

    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "user":
            render_user_message(message)
        elif role == "rewrite":
            st.html(rewrite_card(message.get("prompt", ""), message.get("option", "")))
        elif role == "assumed":
            render_assumed_banner(message, index)
        elif role == "assistant":
            render_assistant_message(message)


def render_empty_state() -> None:
    st.html(
        '<div class="zv-empty">'
        "<h1>What can I help with?</h1>"
        "<p>zeroVague checks for ambiguity before spending tokens.</p>"
        "</div>"
    )
    left, middle, right = st.columns([1, 2.4, 1])
    with middle:
        selected = st.pills(
            "Try a demo prompt",
            list(SUGGESTIONS.keys()),
            key="suggestions",
            label_visibility="collapsed",
        )
    if selected:
        start_prompt(SUGGESTIONS[selected])
        st.rerun()


def render_pending() -> None:
    pending = st.session_state.pending
    if not pending:
        return

    detection = pending["det"]
    meta = detection.get("_meta") or {}
    options = detection.get("options") or []

    with st.container(border=True, key="pending_card"):
        st.html('<div class="zv-eyebrow">Before I answer</div>')
        st.markdown("#### What did you mean?")
        st.html(
            engine.highlight_prompt(
                pending.get("prompt", ""), detection.get("confusing_words") or []
            )
        )
        if detection.get("confusing_words"):
            st.html(chips_html(detection["confusing_words"]))

        st.caption(
            f"{len(options)} materially different meanings · nothing executed yet · "
            f"source `{meta.get('source', 'local')}` · {float(meta.get('latency_ms') or 0):.0f} ms"
        )
        live_error = meta.get("live_error")
        if live_error:
            render_live_api_error(live_error)
        elif meta.get("error"):
            st.error(
                "Live detection failed — showing the local rule-engine fallback. "
                "Check your API key or rate limit.",
                icon=":material/error:",
            )

        for index, option in enumerate(options):
            if st.button(
                option,
                key=f"option_{pending['id']}_{index}",
                width="stretch",
            ):
                resolve(pending["prompt"], option, detection, source="button")
                st.rerun()

        if not options:
            st.caption("No concrete choices were produced. Describe the intended meaning below.")

        if st.button(
            "Let me type what I meant",
            key=f"type_{pending['id']}",
            icon=":material/edit:",
            type="tertiary",
            width="stretch",
        ):
            st.session_state.clarify_open = not st.session_state.clarify_open
            st.rerun()

        if st.session_state.clarify_open:
            with st.form(key=f"clarify_form_{pending['id']}", border=False):
                typed = st.text_area(
                    "Your intended meaning",
                    key=f"typed_{pending['id']}",
                    placeholder="e.g. Change my lab section to batch B2",
                    height=84,
                )
                submitted = st.form_submit_button(
                    "Resolve and answer",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                )
            if submitted:
                if typed.strip():
                    resolve(pending["prompt"], typed.strip(), detection, source="typed")
                    st.rerun()
                else:
                    st.warning("Describe the meaning you intended first.")

        with st.expander("Why this was flagged", icon=":material/search:"):
            render_detection_details(detection)


def render_sidebar(client: engine.LLMClient) -> None:
    ss = st.session_state
    with st.sidebar:
        st.html(brand_html())

        if st.button("New chat", icon=":material/edit:", type="tertiary", width="stretch"):
            reset_conversation()
            st.rerun()

        if client.available:
            st.html(
                '<div class="zv-mode"><span class="zv-dot live"></span>'
                f"Live · {html.escape(str(client.model or 'model'))}</div>"
            )
            st.caption(f"{client.provider} · {client.base_url}")
        else:
            st.html('<div class="zv-mode"><span class="zv-dot"></span>Demo mode · local engine</div>')
            st.caption("Paste a key below for live answers; everything still works offline.")

        # The demo-to-live switch. This is the only key the engine needs: it is
        # passed straight into LLMClient on the next rerun, and a blank value
        # silently falls back to .env credentials or the offline rule engine.
        st.html('<div class="zv-section-label">Live mode</div>')
        st.text_input(
            "API Key (Live Mode)",
            key="api_key",
            type="password",
            placeholder="sk-… / gsk_… / AIza…",
            help=(
                "Paste any OpenAI, Groq or Gemini key. Held in memory for this "
                "session only. Leave blank to use .env or the offline demo engine."
            ),
        )
        st.caption(
            "Blank = use `.env` credentials if present, otherwise the offline demo. "
            "A pasted key routes answers through the live model."
        )
        st.caption(
            "Supports `sk-` (OpenAI), `gsk_` (Groq), or `AIza` (Gemini). "
            "If OpenAI gives a quota error, we recommend using a free Gemini key."
        )

        st.html('<div class="zv-section-label">Demo presets</div>')
        pending_exists = bool(ss.pending)
        if st.button(
            "Change my section",
            key="preset_campus",
            icon=":material/school:",
            type="tertiary",
            width="stretch",
            disabled=pending_exists,
            help="Resolve the pending prompt first." if pending_exists else DEMO_CAMPUS,
        ):
            ss.queued_prompt = DEMO_CAMPUS
        if st.button(
            "Allocate the remaining stock",
            key="preset_supply",
            icon=":material/inventory_2:",
            type="tertiary",
            width="stretch",
            disabled=pending_exists,
            help="Resolve the pending prompt first." if pending_exists else DEMO_SUPPLY,
        ):
            ss.queued_prompt = DEMO_SUPPLY
        st.caption(
            "Pick the same meaning twice, then run a preset again: the next identical "
            "prompt auto-resolves from habit memory."
        )

        st.html('<div class="zv-section-label">Developer dashboard</div>')
        metrics = ss.metrics
        stat_left, stat_right = st.columns(2, gap="small")
        with stat_left:
            st.metric("Tokens Saved", f"{metrics['tokens_saved']:,}")
        with stat_right:
            st.metric("Compute Time Saved", f"{metrics['ms_saved'] / 1000:.1f} s")
        st.caption(
            f"{metrics['interceptions']} interceptions · "
            f"{metrics['auto_resolved']} auto-resolved · "
            f"{metrics['prompts']} prompts screened this session"
        )

        with st.expander("How these numbers are computed", icon=":material/calculate:"):
            st.markdown(
                f"""
One silent guess costs a wrong completion, a correction turn and a second
answer — about **{engine.AVOIDED_LOOP_TOKENS:,} tokens**. A firewall pass costs
about **{engine.FIREWALL_OVERHEAD_TOKENS:,} tokens**, so each interception nets
roughly **{engine.NET_SAVED_TOKENS:,} tokens** and **{engine.SECONDS_PER_LOOP:.1f}s**.

The constants live in `engine.py` and are deliberately conservative.
"""
            )
            stats = engine.get_stats()
            st.caption(
                f"Live API usage this session: {stats['total_tokens']:,} tokens across "
                f"{stats['calls']} call(s), {stats['failures']} failure(s)."
            )

        st.html('<div class="zv-section-label">Habit memory</div>')
        st.text_input(
            "User ID",
            key="user_id",
            help="Preferences are stored per user ID in user_prefs.json.",
        )
        try:
            profile = engine.get_user_profile(ss.user_id)
        except Exception:
            profile = {"events": []}

        events = profile.get("events") or []
        if events:
            st.caption(
                f"{len(events)} explicit choice(s) learned. Auto-resolve needs "
                f"{engine.MIN_SUPPORT} matching choices."
            )
            for event in reversed(events[-3:]):
                st.caption(f"• {_shorten(event.get('option', ''), 60)}")
            if st.button(
                "Reset habit memory",
                icon=":material/delete:",
                type="tertiary",
                width="stretch",
            ):
                engine.reset_user_preferences(ss.user_id)
                st.toast("Habit memory cleared", icon=":material/check_circle:")
                st.rerun()
        else:
            st.caption("No habits yet. Two identical picks unlock auto-resolve.")

        with st.expander("Model routing", icon=":material/tune:"):
            st.selectbox(
                "Provider",
                options=list(PROVIDER_LABELS.keys()),
                format_func=lambda key: PROVIDER_LABELS[key],
                key="provider",
            )
            preset = engine.PROVIDER_PRESETS.get(ss.provider, {})
            st.text_input(
                "Base URL (optional)",
                key="base_url",
                placeholder=preset.get("base_url") or "https://.../v1",
            )
            st.text_input(
                "Model (optional)",
                key="model",
                placeholder=preset.get("model") or "model-name",
            )
            st.toggle(
                "Fast local gate",
                key="fast_gate",
                help="Skip the detector model call when the local gate is very confident a prompt is clear.",
            )
            st.caption(
                "Auto-detect reads the key format (OpenAI `sk-`, Groq `gsk_`, "
                "Gemini `AIza`). Any OpenAI-compatible endpoint works: Ollama, vLLM, etc."
            )

        st.html(
            '<div class="zv-fine">Prototype · habits saved to '
            "<code>user_prefs.json</code> · keys stay in memory</div>"
        )


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------
def main() -> None:
    init_state()
    inject_css()
    client = get_client()  # cheap: no network call until completion

    render_sidebar(client)
    top_bar()

    # A sidebar preset only sets a flag; the work happens here so the spinner
    # appears in the main area, and one rerun refreshes the dashboard counters.
    if st.session_state.queued_prompt:
        queued = st.session_state.queued_prompt
        st.session_state.queued_prompt = None
        start_prompt(queued)
        st.rerun()

    render_messages()

    if not st.session_state.messages:
        render_empty_state()

    render_pending()

    prompt = st.chat_input(
        "Message zeroVague…",
        key="chat_input",
        submit_mode="disable",
    )
    if prompt:
        start_prompt(prompt)
        st.rerun()


main()
