"""Streamlit application for zeroVague's context-aware ambiguity firewall."""

from __future__ import annotations

import base64
import html
import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import streamlit as st
from dotenv import load_dotenv

from engine import AmbiguityFirewallEngine, Interpretation
from knowledge_intelligence import (
    ContextLengthError,
    DocumentProcessingError,
    KnowledgeAnalysisError,
    OllamaUnavailableError,
    PDFSource,
    ProgressUpdate,
    analyze_knowledge,
)


load_dotenv()

st.set_page_config(
    page_title="zeroVague — Prompt intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ESTIMATED_TOKENS_SAVED_PER_CLARIFICATION = 500
ESTIMATED_COMPUTE_SECONDS_SAVED_PER_CLARIFICATION = 2.0
NAVIGATION = (
    ("Dashboard", "⌂"),
    ("AI Prompt Analyzer", "⌕"),
    ("Knowledge Intelligence", "▤"),
    ("Detection History", "◷"),
    ("User Preferences", "◎"),
    ("Model Configuration", "◈"),
    ("About zeroVague", "ⓘ"),
)


@st.cache_resource
def get_engine() -> AmbiguityFirewallEngine:
    return AmbiguityFirewallEngine()


@st.cache_data(ttl=15, show_spinner=False)
def check_ollama_connection(base_url: str) -> tuple[bool, str, list[str]]:
    """Check the configured Ollama server and return available model names."""
    host = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    request = urllib.request.Request(
        f"{host}/api/tags",
        headers={"Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=1.5) as response:
            data = json.loads(response.read().decode("utf-8"))
        models = data.get("models", []) if isinstance(data, dict) else []
        names = [
            str(model.get("name", "")).strip()
            for model in models
            if isinstance(model, dict) and model.get("name")
        ]
        return True, "", names
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return False, str(exc), []


def get_ollama_status() -> tuple[bool, str, list[str]]:
    base_url = (
        os.getenv("OLLAMA_HOST")
        or os.getenv("OPENAI_BASE_URL")
        or "http://localhost:11434"
    )
    return check_ollama_connection(base_url)


def display_model_name(model: str) -> str:
    normalized = model.strip()
    if normalized.lower() in {"gemma3:4b", "gemma3:4b-it"}:
        return "Gemma 3 4B"
    return normalized or "Not configured"


@st.cache_data
def get_firewall_illustration() -> str:
    asset_path = Path(__file__).with_name("assets") / "intent-firewall.svg"
    encoded = base64.b64encode(asset_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def init_state() -> None:
    defaults = {
        "messages": [],
        "pending_ambiguity": None,
        "metrics": {
            "clarifications_confirmed": 0,
            "tokens_saved": 0,
            "compute_seconds_saved": 0.0,
        },
        "detection_history": [],
        "user_id": "demo_user",
        "chat_input_seed": "",
        "active_page": "Dashboard",
        "pending_interpretation_choice": None,
        "selected_interpretation_details": "",
        "manual_clarification_text": "",
        "pending_knowledge": None,
        "knowledge_upload_version": 0,
        "knowledge_report": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def add_assistant_message(content: str, meta: Dict[str, Any] | None = None) -> None:
    st.session_state.messages.append({
        "role": "assistant",
        "content": content,
        "meta": meta or {},
    })


def add_user_message(content: str) -> None:
    st.session_state.messages.append({"role": "user", "content": content})


def get_action_type(text: str) -> str | None:
    text = text.lower()
    if re.search(r"\b(rearrange|reorder|change the order|reorganize)\b", text):
        return "rearrange"
    if re.search(r"\b(switch|transfer|move to another section)\b", text):
        return "switch"
    if re.search(r"\b(assign|allocate)\b", text):
        return "assign"
    if re.search(r"\b(edit|rewrite|modify|update the content|change the content)\b", text):
        return "edit"
    return None


def check_interpretation_conflict(
    selected_interpretation: Interpretation,
    clarification: str,
) -> bool:
    selected_text = " ".join((
        selected_interpretation.label,
        selected_interpretation.description,
        selected_interpretation.rewritten_prompt,
    ))
    selected_action = get_action_type(selected_text)
    clarification_action = get_action_type(clarification)
    return bool(
        selected_action
        and clarification_action
        and selected_action != clarification_action
    )


def highlight_confusing_words(text: str, confusing_words: list[str]) -> str:
    escaped = html.escape(text)
    words = sorted(
        {
            word
            for word in confusing_words
            if isinstance(word, str) and word.strip()
        },
        key=len,
        reverse=True,
    )
    for word in words:
        pattern = re.compile(re.escape(html.escape(word)), flags=re.IGNORECASE)

        def replace_match(match: re.Match[str]) -> str:
            return f"<mark>{match.group(0)}</mark>"

        escaped = pattern.sub(replace_match, escaped)
    return escaped.replace("\n", "<br>")


def render_feedback(message: str, kind: str) -> None:
    feedback = {
        "success": ("✓", "status"),
        "warning": ("!", "status"),
        "error": ("×", "alert"),
    }
    symbol, role = feedback[kind]
    safe_message = html.escape(message).replace("\n", "<br>")
    st.markdown(
        f'<div class="feedback feedback-{kind}" role="{role}">'
        f'<span class="feedback-symbol">{symbol}</span>'
        f'<span>{safe_message}</span></div>',
        unsafe_allow_html=True,
    )


def record_analysis(prompt: str, result: Any) -> None:
    status = "Analysis error" if result.error else (
        "Needs confirmation" if result.is_ambiguous else "Clear"
    )
    st.session_state.detection_history.insert(0, {
        "prompt": prompt,
        "status": status,
        "timestamp": datetime.now().strftime("%b %d, %Y · %I:%M %p"),
        "confusing_words": list(result.confusing_words),
    })


def resolve_ambiguity(
    engine: AmbiguityFirewallEngine,
    interpretation: Interpretation,
    source: str,
) -> None:
    pending = st.session_state.pending_ambiguity
    if not pending:
        return

    original_prompt = pending["result"]["original_prompt"]
    confusing_words = pending["result"].get("confusing_words", [])

    try:
        engine.update_user_preference(
            user_id=st.session_state.user_id,
            original_prompt=original_prompt,
            confusing_words=confusing_words,
            interpretation=interpretation,
        )
    except Exception as exc:
        add_assistant_message(f"Warning: Preference could not be saved: {exc}")

    rewritten = interpretation.rewritten_prompt.strip() or original_prompt
    add_assistant_message(
        f"**Confirmed intent · {source}**\n\n{rewritten}",
        meta={"type": "rewrite"},
    )

    render_feedback("Intent confirmed. Generating your response.", "success")
    knowledge_task = pending.get("knowledge_task")
    if knowledge_task:
        knowledge_task["intent"] = rewritten
        knowledge_task["confirmed_intent"] = True
        knowledge_task["last_error"] = ""
        knowledge_task["failed_stage"] = ""
        st.session_state.pending_knowledge = knowledge_task
        st.session_state.knowledge_report = ""
        _run_knowledge_analysis(knowledge_task, engine)
        st.session_state.pending_ambiguity = None
        return
    with st.spinner("Generating your confirmed answer..."):
        response = engine.generate_final_answer(rewritten)

    if response.get("ok") == "true":
        add_assistant_message(response.get("answer", ""))
        st.session_state.metrics["clarifications_confirmed"] += 1
        st.session_state.metrics["tokens_saved"] += ESTIMATED_TOKENS_SAVED_PER_CLARIFICATION
        st.session_state.metrics["compute_seconds_saved"] += (
            ESTIMATED_COMPUTE_SECONDS_SAVED_PER_CLARIFICATION
        )
    else:
        add_assistant_message(
            "I couldn't generate the final answer.\n\n"
            f"{response.get('error', 'Unknown error.')}\n\n"
            "Check your model settings and try again."
        )
    st.session_state.pending_ambiguity = None


def handle_new_prompt(
    engine: AmbiguityFirewallEngine,
    prompt: str,
    documents: list[PDFSource] | None = None,
) -> None:
    prompt = prompt.strip()
    if not prompt:
        return

    knowledge_task = None
    if documents:
        knowledge_task = {
            "documents": documents,
            "request": prompt,
            "intent": prompt,
            "confirmed_intent": False,
            "last_error": "",
            "failed_stage": "",
        }
        st.session_state.knowledge_report = ""

    add_user_message(prompt)
    with st.spinner("Checking your prompt for ambiguity..."):
        result = engine.detect_ambiguity(prompt, user_id=st.session_state.user_id)
    record_analysis(prompt, result)

    if result.error:
        add_assistant_message(
            "Ambiguity analysis encountered an issue.\n\n"
            f"{result.error}\n\nThe prompt was not executed. Please retry."
        )
        return

    if result.is_ambiguous:
        st.session_state.pending_interpretation_choice = None
        st.session_state.selected_interpretation_details = ""
        st.session_state.manual_clarification_text = ""
        st.session_state.pending_ambiguity = {
            "result": result.to_dict(),
            "manual_text": "",
            "selected_interpretation_id": None,
            "knowledge_task": knowledge_task,
        }
        add_assistant_message(
            "I found more than one plausible meaning. Choose the intent you meant "
            "and confirm the missing details before I continue.",
            meta={"type": "ambiguity_detected"},
        )
        return

    if knowledge_task:
        st.session_state.pending_knowledge = knowledge_task
        _run_knowledge_analysis(knowledge_task, engine)
        return

    with st.spinner("Generating your answer..."):
        response = engine.generate_final_answer(prompt)
    if response.get("ok") == "true":
        add_assistant_message(response.get("answer", ""))
    else:
        add_assistant_message(
            "The prompt was clear, but answer generation failed.\n\n"
            f"{response.get('error', 'Unknown error.')}"
        )


def _run_knowledge_analysis(
    task: dict[str, Any],
    engine: AmbiguityFirewallEngine,
) -> bool:
    labels = {
        "extracting_pdf": "Extracting PDF",
        "reading_pages": "Reading source pages",
        "splitting_document": "Splitting document into chunks",
        "analyzing_chunks": "Analyzing chunks",
        "consolidating_findings": "Consolidating findings",
        "generating_report": "Generating final report",
    }
    progress_bar = st.progress(0.0, text="Extracting PDF")
    progress_detail = st.empty()

    def update_progress(update: ProgressUpdate) -> None:
        label = labels.get(update.stage, update.stage.replace("_", " ").title())
        fraction = update.current / update.total if update.total else 0.0
        if update.detail.startswith("Report complete"):
            task["progress_summary"] = update.detail
        progress_bar.progress(
            min(1.0, max(0.0, fraction)),
            text=label,
        )
        progress_detail.caption(update.detail)

    try:
        report = analyze_knowledge(
            task["documents"],
            task["intent"],
            engine.llm,
            on_progress=update_progress,
        )
    except OllamaUnavailableError as exc:
        task["last_error"] = str(exc)
        task["failed_stage"] = exc.stage
        add_assistant_message(
            f"Ollama connection error during {exc.stage.replace('_', ' ')}.\n\n"
            f"{exc}\n\nYour PDF sources and confirmed intent are saved. Retry when Ollama is available."
        )
        render_feedback("Ollama is unavailable. Your source and intent are saved for retry.", "error")
        return False
    except ContextLengthError as exc:
        task["last_error"] = str(exc)
        task["failed_stage"] = exc.stage
        add_assistant_message(
            f"Context-length error during {exc.stage.replace('_', ' ')}.\n\n"
            f"{exc}\n\nYour PDF sources and confirmed intent are saved for retry."
        )
        render_feedback("The model context limit was reached. Your source and intent are saved.", "error")
        return False
    except KnowledgeAnalysisError as exc:
        task["last_error"] = str(exc)
        task["failed_stage"] = exc.stage
        add_assistant_message(
            f"Knowledge analysis failed during {exc.stage.replace('_', ' ')}.\n\n"
            f"{exc}\n\nYour PDF sources and confirmed intent are saved for retry."
        )
        render_feedback(
            f"Knowledge analysis failed during {exc.stage.replace('_', ' ')}. "
            "Your source and intent are saved.",
            "error",
        )
        return False
    except DocumentProcessingError as exc:
        task["last_error"] = str(exc)
        task["failed_stage"] = exc.stage
        add_assistant_message(
            f"Document processing failed during {exc.stage.replace('_', ' ')}.\n\n"
            f"{exc}\n\nYour PDF sources and confirmed intent are saved for retry."
        )
        render_feedback(
            f"Document processing failed during {exc.stage.replace('_', ' ')}. "
            "Your source and intent are saved.",
            "error",
        )
        return False

    st.session_state.pending_knowledge = None
    st.session_state.knowledge_report = report
    st.session_state.knowledge_upload_version += 1
    add_assistant_message(report, meta={"type": "knowledge_brief"})
    progress_bar.progress(1.0, text="Knowledge brief complete")
    progress_detail.caption(
        task.get(
            "progress_summary",
            "All source pages and document chunks were processed.",
        )
    )
    return True


def render_pending_ambiguity(engine: AmbiguityFirewallEngine) -> None:
    pending = st.session_state.pending_ambiguity
    if not pending:
        return

    result = pending["result"]
    interpretations = result.get("interpretations", [])
    confusing_words = result.get("confusing_words", [])
    suggestion = result.get("suggested_preference")
    knowledge_task = pending.get("knowledge_task")
    st.markdown(
        '<div class="section-eyebrow">INTENT REVIEW</div>'
        '<h2 class="section-title">Confirm what you meant</h2>'
        '<div class="ambiguity-warning"><span class="warning-symbol">!</span>'
        '<div><b>Ambiguity detected</b><p>Your prompt is paused. Choose an interpretation '
        'and confirm the missing details before a response is generated.</p></div></div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("**Your prompt**")
        st.markdown(
            '<div class="prompt-preview">'
            + highlight_confusing_words(
                result.get("original_prompt", ""),
                confusing_words,
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        if knowledge_task:
            filenames = ", ".join(
                source.filename for source in knowledge_task["documents"]
            )
            st.info(
                f"PDF sources saved for after confirmation: {filenames}. "
                "Only your task request was sent to the intent checkpoint."
            )
        st.markdown("**Literal reading**")
        st.write(result.get("literal_meaning", "Not available."))
        if confusing_words:
            chips = "".join(
                f'<span class="word-chip">{html.escape(word)}</span>'
                for word in confusing_words
            )
            st.markdown(
                f'<div class="eyebrow-label">AMBIGUOUS PHRASES</div>'
                f'<div class="chip-row">{chips}</div>',
                unsafe_allow_html=True,
            )
        if suggestion:
            st.info(
                f"Preference suggestion: **{suggestion.get('label')}** — "
                f"{suggestion.get('reason', '')} This is only a suggestion; "
                "your confirmation is still required."
            )

        interp_objects = [
            Interpretation(**item)
            for item in interpretations
        ]
        interp_by_id = {interp.id: interp for interp in interp_objects}
        selected_id = pending.get("selected_interpretation_id")

        if not selected_id:
            if interp_objects:
                st.markdown(
                    '<div class="interpretation-heading">Choose the meaning '
                    'that matches your intent</div>',
                    unsafe_allow_html=True,
                )
                choice = st.session_state.get("pending_interpretation_choice")
                for offset in range(0, len(interp_objects), 2):
                    card_cols = st.columns(2)
                    for col, interp in zip(
                        card_cols,
                        interp_objects[offset:offset + 2],
                    ):
                        with col:
                            is_selected = choice == interp.id
                            is_suggested = bool(
                                suggestion
                                and suggestion.get("interpretation_id") == interp.id
                            )
                            card_class = (
                                "interpretation-card selected"
                                if is_selected
                                else "interpretation-card"
                            )
                            badge = (
                                '<span class="suggestion-badge">PAST PREFERENCE</span>'
                                if is_suggested
                                else ""
                            )
                            st.markdown(
                                f'<div class="{card_class}">{badge}'
                                f'<div class="interpretation-card-title">'
                                f'{html.escape(interp.label)}</div>'
                                f'<div class="interpretation-card-description">'
                                f'{html.escape(interp.description)}</div></div>',
                                unsafe_allow_html=True,
                            )
                            if st.button(
                                "Selected" if is_selected else "Select this meaning",
                                key=f"select_interpretation_{interp.id}",
                                type="primary" if is_selected else "secondary",
                                use_container_width=True,
                                disabled=is_selected,
                            ):
                                st.session_state.pending_interpretation_choice = interp.id
                                st.rerun()

                if st.button(
                    "Continue with this meaning",
                    type="primary",
                    key="continue_selected_interpretation",
                ):
                    if not choice:
                        render_feedback("Choose an interpretation to continue.", "error")
                    else:
                        pending["selected_interpretation_id"] = choice
                        st.rerun()
            else:
                render_feedback(
                    "No interpretation options were returned. Please explain your intention manually.",
                    "warning",
                )
        else:
            selected_interp = interp_by_id.get(selected_id)
            if selected_interp is None:
                render_feedback("The selected interpretation is unavailable.", "error")
                pending["selected_interpretation_id"] = None
                st.rerun()
                return

            st.markdown(f"**Selected meaning:** {selected_interp.label}")
            st.caption(selected_interp.description)
            clarification = st.text_area(
                "Add the details needed to complete your intent",
                key="selected_interpretation_details",
                placeholder=(
                    "For example, name the sections and the order you want."
                ),
            )
            confirm_col, change_col = st.columns(2)
            with confirm_col:
                if st.button(
                    "Confirm and generate",
                    type="primary",
                    use_container_width=True,
                    key="confirm_selected_interpretation",
                ):
                    clarification = clarification.strip()
                    if not clarification:
                        render_feedback("Please add the missing details first.", "error")
                    elif check_interpretation_conflict(selected_interp, clarification):
                        render_feedback(
                            "That detail conflicts with the selected meaning. "
                            "Choose another interpretation or revise your clarification.",
                            "error",
                        )
                    else:
                        confirmed_interp = Interpretation(
                            id=selected_interp.id,
                            label=selected_interp.label,
                            description=selected_interp.description,
                            rewritten_prompt=(
                                f"{selected_interp.rewritten_prompt}\n\n"
                                f"Additional details supplied by the user: {clarification}"
                            ),
                        )
                        resolve_ambiguity(
                            engine,
                            confirmed_interp,
                            source="selected interpretation",
                        )
                        st.rerun()
            with change_col:
                if st.button(
                    "Choose a different meaning",
                    use_container_width=True,
                    key="change_selected_interpretation",
                ):
                    pending["selected_interpretation_id"] = None
                    st.session_state.pending_interpretation_choice = None
                    st.session_state.selected_interpretation_details = ""
                    st.rerun()

        st.divider()
        st.markdown("**Or explain your intention in your own words**")
        manual = st.text_area(
            "Manual clarification",
            key="manual_clarification_text",
            placeholder="Add the context or specifics that were missing...",
            label_visibility="collapsed",
        )
        manual_col, cancel_col = st.columns(2)
        with manual_col:
            if st.button(
                "Confirm my clarification",
                use_container_width=True,
                key="confirm_manual_intention",
            ):
                manual_text = manual.strip()
                if not manual_text:
                    render_feedback(
                        "Enter your intended meaning before confirming.",
                        "error",
                    )
                else:
                    manual_interp = Interpretation(
                        id="manual_clarification",
                        label="Manual clarification",
                        description="User manually clarified intent.",
                        rewritten_prompt=(
                            f"{result.get('original_prompt', '')}\n\n"
                            f"User clarification: {manual_text}"
                        ),
                    )
                    resolve_ambiguity(
                        engine,
                        manual_interp,
                        source="manual clarification",
                    )
                    st.rerun()
        with cancel_col:
            if st.button(
                "Cancel prompt",
                use_container_width=True,
                key="cancel_pending_prompt",
            ):
                st.session_state.pending_ambiguity = None
                add_assistant_message(
                    "The pending prompt was cancelled. Nothing was executed."
                )
                st.rerun()


def render_sidebar(engine: AmbiguityFirewallEngine) -> None:
    connected, _, _ = get_ollama_status()
    model_name = display_model_name(getattr(engine.llm, "model", ""))
    pending = bool(st.session_state.pending_ambiguity)
    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup">'
            '<div class="brand-mark">◈</div>'
            '<div><div class="brand-name">zeroVague</div>'
            '<div class="brand-caption">INTENT FIREWALL</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-label">WORKSPACE</div>', unsafe_allow_html=True)
        for label, icon in NAVIGATION:
            is_active = st.session_state.active_page == label
            if st.button(
                f"{icon}   {label}",
                key=f"nav_{label}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                disabled=pending and label != "AI Prompt Analyzer",
            ):
                st.session_state.active_page = label
                st.rerun()

        st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="model-status-card">'
            '<div class="model-status-top"><span class="status-dot '
            + ("online" if connected else "offline")
            + '"></span><span>LOCAL MODEL</span></div>'
            f'<div class="model-status-name">{html.escape(model_name)}</div>'
            '<div class="model-status-foot">'
            + ("Ollama connected" if connected else "Ollama unavailable")
            + "</div></div>",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-label settings-label">SETTINGS</div>', unsafe_allow_html=True)
        if st.button("⚙   Open preferences", key="sidebar_settings", use_container_width=True):
            st.session_state.active_page = "User Preferences"
            st.rerun()


def render_message_history() -> None:
    if not st.session_state.messages:
        st.markdown(
            '<div class="empty-state">'
            '<div class="empty-orbit">◈</div>'
            '<div class="empty-title">Your prompt workspace is ready</div>'
            '<div class="empty-copy">Start with a prompt below. zeroVague checks intent '
            'before any ambiguous request is sent to your model.</div></div>',
            unsafe_allow_html=True,
        )
        return
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def render_dashboard(engine: AmbiguityFirewallEngine) -> None:
    metrics = st.session_state.metrics
    history = st.session_state.detection_history
    total = len(history)
    ambiguous = sum(item["status"] == "Needs confirmation" for item in history)
    clarified = metrics["clarifications_confirmed"]
    pending_count = int(st.session_state.pending_ambiguity is not None)
    rate = f"{(ambiguous / total * 100):.0f}%" if total else "—"
    illustration = get_firewall_illustration()

    st.markdown(
        '<div class="hero-panel"><div class="hero-copy">'
        '<div class="hero-kicker"><span class="hero-kicker-dot"></span> '
        'THE INTENT FIREWALL</div>'
        '<h1>Welcome to zeroVague</h1>'
        '<p class="hero-tagline">Intercept ambiguity. Confirm intent. Generate accurately.</p>'
        '<p class="hero-description">Understand the intention behind every prompt '
        'before AI executes it.</p>'
        '</div>'
        f'<img class="hero-image" src="{illustration}" '
        'alt="AI neural network protected by a digital intent firewall"></div>',
        unsafe_allow_html=True,
    )
    action_col, _ = st.columns([1, 3])
    with action_col:
        if st.button(
            "Analyze a prompt  →",
            type="primary",
            use_container_width=True,
            key="dashboard_analyze",
        ):
            st.session_state.active_page = "AI Prompt Analyzer"
            st.rerun()

    st.markdown('<div class="section-eyebrow">WORKSPACE OVERVIEW</div>', unsafe_allow_html=True)
    metric_cols = st.columns(4)
    cards = (
        ("Total prompts", str(total), "Analyzed this session", "↗", "cyan"),
        ("Ambiguous", str(ambiguous), "Need your intent", "⌕", "amber"),
        ("Confirmed", str(clarified), "Approved by you", "✓", "green"),
        ("Pending", str(pending_count), "Awaiting confirmation", "◌", "violet"),
    )
    for col, (title, value, caption, symbol, accent) in zip(metric_cols, cards):
        with col:
            st.markdown(
                f'<div class="metric-card accent-{accent}"><div class="metric-head">'
                f'<span>{html.escape(title)}</span><span class="metric-icon">{symbol}</span></div>'
                f'<div class="metric-value">{value}</div>'
                f'<div class="metric-caption">{html.escape(caption)}</div></div>',
                unsafe_allow_html=True,
            )

    latest_col, process_col = st.columns([1.25, 1])
    with latest_col:
        st.markdown('<div class="panel-heading"><div><div class="section-eyebrow">RECENT ACTIVITY</div>'
                    '<div class="panel-title">Your latest checks</div></div></div>', unsafe_allow_html=True)
        if not history:
            st.markdown(
                '<div class="surface-card empty-activity"><div class="muted-copy">'
                'Your prompt activity will appear here after your first analysis.</div></div>',
                unsafe_allow_html=True,
            )
        else:
            for item in history[:4]:
                status_class = "warning" if item["status"] == "Needs confirmation" else (
                    "error" if item["status"] == "Analysis error" else "success"
                )
                st.markdown(
                    f'<div class="activity-row"><div class="activity-indicator {status_class}"></div>'
                    f'<div class="activity-content"><div class="activity-prompt">'
                    f'{html.escape(item["prompt"][:100])}</div><div class="activity-time">'
                    f'{html.escape(item["timestamp"])}</div></div>'
                    f'<span class="activity-status {status_class}">{html.escape(item["status"])}</span></div>',
                    unsafe_allow_html=True,
                )
    with process_col:
        st.markdown(
            '<div class="section-eyebrow">HOW IT WORKS</div>'
            '<div class="panel-title">Clarity before generation</div>'
            '<div class="surface-card process-card">'
            '<div class="process-step"><span class="step-index">01</span><div><b>Analyze</b>'
            '<p>Identify unclear references and possible meanings.</p></div></div>'
            '<div class="process-step"><span class="step-index">02</span><div><b>Confirm</b>'
            '<p>You choose the intended meaning. Nothing ambiguous runs automatically.</p></div></div>'
            '<div class="process-step"><span class="step-index">03</span><div><b>Generate</b>'
            '<p>Your model responds only after intent is clear.</p></div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
    st.caption(
        f"{rate} of analyzed prompts needed clarification · "
        f"{metrics['tokens_saved']:,} estimated tokens and "
        f"{metrics['compute_seconds_saved']:.1f}s compute time saved. Savings are estimates."
    )


def render_analyzer(engine: AmbiguityFirewallEngine) -> None:
    st.markdown('<div class="section-eyebrow">AI WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">AI Prompt Analyzer</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">A clarity check before your model responds. '
        'Ambiguous prompts always wait for your confirmation.</p>',
        unsafe_allow_html=True,
    )
    if st.session_state.pending_ambiguity:
        render_pending_ambiguity(engine)
    else:
        render_message_history()
        if st.session_state.pending_knowledge:
            render_pending_knowledge(engine)

    if st.session_state.pending_ambiguity:
        st.markdown(
            '<div class="paused-composer"><span class="status-dot offline"></span>'
            'Prompt submission is paused until you confirm or cancel this intent.</div>',
            unsafe_allow_html=True,
        )
    else:
        prompt = st.chat_input(
            "Ask anything — zeroVague checks intent before generation",
            key="prompt_chat_input",
        )
        if prompt:
            handle_new_prompt(engine, prompt)
            st.rerun()


def render_pending_knowledge(engine: AmbiguityFirewallEngine) -> None:
    task = st.session_state.pending_knowledge
    if not task:
        return
    filenames = ", ".join(source.filename for source in task["documents"])
    with st.container(border=True):
        st.markdown("#### Knowledge analysis needs attention")
        st.caption(
            f"Saved sources: {filenames}. "
            f"Confirmed task: {task['intent']}"
        )
        if task.get("last_error"):
            st.error(task["last_error"])
        if st.button(
            "Retry knowledge analysis",
            type="primary",
            key="retry_knowledge_analysis",
        ):
            if _run_knowledge_analysis(task, engine):
                st.rerun()


def render_knowledge_workspace(engine: AmbiguityFirewallEngine) -> None:
    st.markdown('<div class="section-eyebrow">SOURCE ANALYSIS</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Knowledge Intelligence</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Analyze PDF sources in bounded chunks. '
        'Ambiguous task requests still pause for your interpretation and confirmation.</p>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Chunk sizing and overlap can be tuned with "
        "`ZERO_VAGUE_CHUNK_SIZE_CHARS` and `ZERO_VAGUE_CHUNK_OVERLAP_CHARS`. "
        "The default input budget reserves context for instructions and the model reply."
    )
    with st.form("knowledge_request_form"):
        request = st.text_area(
            "What should I learn from these documents?",
            key="knowledge_request_text",
            placeholder="For example, explain the core concepts and compare the methods.",
        )
        uploads = st.file_uploader(
            "PDF sources",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"knowledge_pdf_uploads_{st.session_state.knowledge_upload_version}",
            help="Upload one or more PDFs. Image-only files need OCR, which is not enabled.",
        )
        submitted = st.form_submit_button(
            "Analyze sources",
            type="primary",
        )

    if submitted:
        if st.session_state.pending_knowledge:
            render_feedback(
                "Retry the saved analysis before starting another request. "
                "Its PDF sources and confirmed intent are retained.",
                "warning",
            )
        elif not request.strip():
            render_feedback("Enter a task request before starting analysis.", "error")
        else:
            request = request.strip()
            documents = [
                PDFSource(filename=upload.name, content=upload.getvalue())
                for upload in (uploads or [])
            ]
            st.session_state.knowledge_report = ""
            handle_new_prompt(engine, request, documents=documents)
            if st.session_state.pending_ambiguity:
                st.session_state.active_page = "AI Prompt Analyzer"
                st.rerun()

    if st.session_state.pending_knowledge:
        render_pending_knowledge(engine)
    elif st.session_state.knowledge_report:
        st.markdown(st.session_state.knowledge_report)
    elif not st.session_state.pending_ambiguity:
        render_message_history()


def render_history() -> None:
    st.markdown('<div class="section-eyebrow">SESSION LOG</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Detection History</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">A private, session-only record of prompts analyzed in this workspace.</p>',
        unsafe_allow_html=True,
    )
    entries = st.session_state.detection_history
    if not entries:
        st.markdown(
            '<div class="surface-card empty-activity"><div class="panel-title">No checks yet</div>'
            '<div class="muted-copy">Analyzed prompts will show up here during this session.</div></div>',
            unsafe_allow_html=True,
        )
        return
    for item in entries:
        status_class = "warning" if item["status"] == "Needs confirmation" else (
            "error" if item["status"] == "Analysis error" else "success"
        )
        with st.container(border=True):
            top_col, status_col = st.columns([4, 1])
            with top_col:
                st.caption(item["timestamp"])
                st.markdown(f"**{item['prompt']}**")
                if item["confusing_words"]:
                    st.caption("Ambiguous phrases: " + ", ".join(item["confusing_words"]))
            with status_col:
                st.markdown(
                    f'<span class="activity-status {status_class}">'
                    f'{html.escape(item["status"])}</span>',
                    unsafe_allow_html=True,
                )


def render_preferences(engine: AmbiguityFirewallEngine) -> None:
    st.markdown('<div class="section-eyebrow">PERSONALIZATION</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">User Preferences</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Past choices can inform future suggestions, but never replace your confirmation.</p>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown("#### Preference memory")
        st.text_input(
            "User ID",
            key="user_id",
            help="Preference suggestions are saved under this user ID.",
        )
        users = engine.preferences.load().get("users", {})
        current = users.get(st.session_state.user_id, {})
        pattern_count = len(current.get("ambiguity_patterns", {}))
        history_count = len(current.get("history", []))
        stat_cols = st.columns(2)
        stat_cols[0].metric("Learned patterns", pattern_count)
        stat_cols[1].metric("Recorded choices", history_count)
        st.caption("Stored locally in user_prefs.json. Suggestions are never auto-applied.")
        clear_col, _ = st.columns([1, 2])
        with clear_col:
            if st.button(
                "Clear this user's preferences",
                key="clear_user_preferences",
                use_container_width=True,
            ):
                try:
                    engine.clear_preferences(st.session_state.user_id)
                    render_feedback("Preferences cleared for this user.", "success")
                    st.rerun()
                except Exception as exc:
                    render_feedback(f"Could not clear preferences: {exc}", "error")
        if st.button(
            "Clear all saved preferences",
            key="clear_all_preferences",
            type="secondary",
        ):
            try:
                engine.clear_preferences(None)
                render_feedback("All saved preferences cleared.", "success")
                st.rerun()
            except Exception as exc:
                render_feedback(f"Could not clear preferences: {exc}", "error")


def render_model_configuration(engine: AmbiguityFirewallEngine) -> None:
    connected, error, models = get_ollama_status()
    model_name = display_model_name(getattr(engine.llm, "model", ""))
    st.markdown('<div class="section-eyebrow">RUNTIME</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Model Configuration</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Check the local model connection used by your prompt workflow.</p>',
        unsafe_allow_html=True,
    )
    status_title = "Ollama is connected" if connected else "Ollama is not reachable"
    status_copy = (
        "The local Ollama API responded successfully."
        if connected
        else "Check that Ollama is running and that your configured endpoint is correct."
    )
    st.markdown(
        f'<div class="connection-card"><span class="status-dot '
        f'{"online" if connected else "offline"}"></span><div><b>{status_title}</b>'
        f'<div class="muted-copy">{status_copy}</div></div></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown("#### Active model")
        st.markdown(f'<div class="config-model-name">{html.escape(model_name)}</div>',
                    unsafe_allow_html=True)
        st.caption(f"Runtime model identifier: `{html.escape(getattr(engine.llm, 'model', ''))}`")
        if connected:
            st.caption(
                "Models available in Ollama: "
                + (", ".join(models) if models else "No local models were reported.")
            )
        elif error:
            st.caption(f"Connection detail: {error}")
    with st.expander("Connection settings"):
        st.write(
            "The existing OpenAI-compatible client reads `OPENAI_API_KEY`, "
            "`OPENAI_BASE_URL`, and `MODEL_NAME` from your environment. "
            "For Ollama, point `OPENAI_BASE_URL` to its `/v1` endpoint and set "
            "`MODEL_NAME` to the installed model. The status check uses "
            "`OLLAMA_HOST` when provided, otherwise the configured base URL."
        )


def render_about() -> None:
    st.markdown('<div class="section-eyebrow">ABOUT THE PRODUCT</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">About zeroVague</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">A context-aware ambiguity firewall for language models.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="surface-card about-card"><div class="about-copy">'
        '<div class="about-mark">◈</div>'
        '<div class="panel-title">AI understands possibilities.<br>'
        '<span>Humans provide intention.</span></div>'
        '<p>zeroVague helps people and AI systems align on what a prompt means '
        'before a model acts on it. It detects unclear language, presents distinct '
        'interpretations, and keeps the user in control of the final intent.</p>'
        '<div class="about-tagline">Intercept ambiguity. Confirm intent. Generate accurately.</div>'
        '<div class="about-principles"><span>Human confirmation</span>'
        '<span>Preference suggestions only</span><span>Local model compatible</span></div></div>'
        f'<img class="about-art" src="{get_firewall_illustration()}" '
        'alt="Neural network and shield representing human-guided AI"></div>',
        unsafe_allow_html=True,
    )


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
        :root { --bg:#090c14; --surface:#101522; --surface-2:#141b2a; --line:#222b3b;
          --text:#edf1fa; --muted:#8c97aa; --purple:#8b7bff; --cyan:#5fd4e8; }
        html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
        .stApp { background:radial-gradient(ellipse at 68% 0%,rgba(75,82,160,.12),transparent 38%),var(--bg); color:var(--text); }
        [data-testid="stHeader"] { background:rgba(9,12,20,.75); }
        [data-testid="stSidebar"] { background:#0c1019; border-right:1px solid #1d2533; }
        [data-testid="stSidebar"] > div:first-child { padding:1.35rem 1rem 1rem; }
        [data-testid="stMainBlockContainer"] { max-width:1420px; padding:2.2rem 3.2rem 5rem; }
        h1,h2,h3,h4 { color:var(--text)!important; font-family:'Manrope',sans-serif!important; letter-spacing:-.035em; }
        p, label, [data-testid="stCaptionContainer"] { color:var(--muted); }
        .brand-lockup { display:flex; align-items:center; gap:11px; padding:3px 8px 26px; }
        .brand-mark,.about-mark { display:grid; place-items:center; color:#d5d0ff; background:linear-gradient(145deg,#29254b,#171c31); border:1px solid #403c68; border-radius:12px; width:38px; height:38px; font-size:22px; box-shadow:0 6px 24px #15132d; }
        .brand-name { color:#f2f4fb; font:700 17px 'Manrope',sans-serif; letter-spacing:-.04em; }
        .brand-caption { margin-top:3px; color:#778197; font-size:9px; font-weight:700; letter-spacing:.14em; }
        .sidebar-label,.section-eyebrow,.eyebrow-label { color:#77839a; font-size:10px; font-weight:700; letter-spacing:.14em; margin:4px 8px 10px; }
        [data-testid="stSidebar"] .stButton { margin:2px 0; }
        [data-testid="stSidebar"] .stButton > button { border:1px solid transparent; background:transparent; color:#aab3c4; text-align:left; height:40px; padding-left:13px; font-size:13px; }
        [data-testid="stSidebar"] .stButton > button:hover { color:#f2f3fc; background:#151b29; border-color:#222b3c; }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] { background:#1d2037; border-color:#39365f; color:#dcd8ff; }
        .sidebar-spacer { height:clamp(35px,18vh,210px); }
        .model-status-card { margin:0 5px 16px; border:1px solid #242d3c; border-radius:12px; background:#111722; padding:13px 14px; }
        .model-status-top { display:flex; align-items:center; gap:8px; color:#818da1; font-size:9px; font-weight:700; letter-spacing:.13em; }
        .status-dot { display:inline-block; flex:0 0 7px; width:7px; height:7px; border-radius:50%; }
        .status-dot.online { background:#42d7a1; box-shadow:0 0 10px #42d7a180; }
        .status-dot.offline { background:#e39a69; box-shadow:0 0 8px #e39a6940; }
        .model-status-name { color:#edf1fa; font-size:13px; font-weight:600; margin:10px 0 3px; }
        .model-status-foot { color:#7f8a9e; font-size:11px; }
        .settings-label { margin-top:4px; }
        .hero-panel { position:relative; overflow:hidden; min-height:225px; display:flex; align-items:center; padding:38px 44px; margin:5px 0 18px; border:1px solid #2a3047; border-radius:19px; background:radial-gradient(ellipse at 81% 52%,rgba(92,88,185,.22),transparent 38%),linear-gradient(115deg,#121827 0%,#15182a 60%,#111827 100%); }
        .hero-copy { position:relative; z-index:1; }
        .hero-kicker { color:#a9a0ff; font-size:10px; font-weight:700; letter-spacing:.16em; }
        .hero-kicker-dot { display:inline-block; width:6px; height:6px; border-radius:50%; background:#8d82ff; margin:0 5px 1px 0; box-shadow:0 0 12px #8274ff; }
        .hero-panel h1 { font-size:clamp(27px,3vw,38px); margin:17px 0 8px; }
        .hero-panel p { color:#a7afc0; font-size:14px; margin:0; max-width:510px; }
        .hero-orb { position:absolute; right:10%; top:50%; transform:translateY(-50%); width:180px; height:180px; display:grid; place-items:center; border-radius:50%; background:radial-gradient(circle at 42% 38%,#655cc0 0%,#34345f 34%,#181d31 68%); border:1px solid #7168bb55; box-shadow:0 0 80px #6861d126,inset 0 0 35px #9691ff20; }
        .hero-orb:before,.hero-orb:after { content:''; position:absolute; border:1px solid #8e87dc45; border-radius:50%; inset:-15px; }
        .hero-orb:after { inset:-31px; border-color:#6d71b32a; }
        .hero-orb span { font-size:50px; color:#e1ddff; text-shadow:0 0 25px #a29aff; }
        .stButton > button[kind="primary"] { background:linear-gradient(110deg,#7467eb,#6558d2); border:1px solid #887cf6; color:white; box-shadow:0 5px 18px #665ad133; transition:transform .15s,filter .15s; }
        .stButton > button[kind="primary"]:hover { filter:brightness(1.12); transform:translateY(-1px); }
        .stButton > button { border-color:#293244; border-radius:9px; color:#d9dfeb; background:#131a27; min-height:39px; }
        .stButton > button:hover { border-color:#56517f; color:#fff; }
        .section-eyebrow { margin:27px 0 14px; }
        .metric-card { background:linear-gradient(145deg,#121927,#101520); border:1px solid #232c3c; border-radius:13px; padding:17px 18px 16px; min-height:116px; }
        .metric-head { display:flex; justify-content:space-between; color:#98a3b6; font-size:11px; font-weight:600; }
        .metric-icon { color:#a69aff; font-size:15px; }
        .metric-value { color:#f1f3fa; font:700 27px 'Manrope',sans-serif; margin-top:13px; letter-spacing:-.04em; }
        .metric-caption { color:#758196; font-size:10px; margin-top:3px; }
        .panel-heading { display:flex; justify-content:space-between; align-items:center; margin-top:27px; }
        .panel-heading .section-eyebrow { margin:0 0 5px; }
        .panel-title { color:#e9edf6; font:650 16px 'Manrope',sans-serif; letter-spacing:-.025em; margin:0 0 13px; }
        .surface-card { background:#101621; border:1px solid #232c3b; border-radius:13px; }
        .empty-activity { padding:23px 20px; }
        .muted-copy { color:#8792a5; font-size:12px; line-height:1.65; }
        .activity-row { display:flex; align-items:center; gap:12px; padding:14px 5px; border-bottom:1px solid #202838; }
        .activity-row:last-child { border-bottom:0; }
        .activity-indicator { flex:0 0 7px; width:7px; height:7px; border-radius:50%; }
        .activity-indicator.success { background:#49cda0; }.activity-indicator.warning { background:#edb76e; }.activity-indicator.error { background:#e27e86; }
        .activity-content { min-width:0; flex:1; }
        .activity-prompt { color:#dce1ec; font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:400px; }
        .activity-time { color:#748096; font-size:10px; margin-top:4px; }
        .activity-status { display:inline-block; white-space:nowrap; border-radius:20px; padding:4px 8px; font-size:9px; font-weight:600; }
        .activity-status.success { color:#7bdbb7; background:#17352f; }.activity-status.warning { color:#edc583; background:#382d1c; }.activity-status.error { color:#ec9ca3; background:#382126; }
        .process-card { padding:8px 18px; }
        .process-step { display:flex; gap:14px; padding:15px 0; border-bottom:1px solid #202838; }
        .process-step:last-child { border:0; }
        .step-index { color:#9d91ff; font:600 11px 'Manrope',sans-serif; padding-top:2px; }
        .process-step b { color:#e4e9f3; font-size:12px; }
        .process-step p { color:#8994a8; font-size:11px; line-height:1.5; margin:5px 0 0; }
        .page-title { font-size:32px!important; margin:2px 0 5px!important; }
        .page-subtitle { color:#929db0; font-size:13px; margin:0 0 25px; }
        .empty-state { text-align:center; padding:48px 25px 38px; border:1px dashed #293246; border-radius:16px; background:linear-gradient(140deg,#111725,#0e131d); max-width:680px; margin:20px auto; }
        .empty-orbit { margin:0 auto 15px; display:grid; place-items:center; width:47px; height:47px; border:1px solid #494276; border-radius:15px; color:#beb5ff; background:#1c1c37; font-size:24px; }
        .empty-title { color:#e9edf7; font:650 16px 'Manrope',sans-serif; }
        .empty-copy { color:#8691a5; font-size:12px; line-height:1.7; max-width:440px; margin:8px auto 0; }
        [data-testid="stChatMessage"] { border:1px solid #222b3a; background:#101621; border-radius:13px; padding:15px 18px; }
        [data-testid="stChatInput"] { border-color:#30394a; background:#111722; border-radius:13px; }
        [data-testid="stChatInput"] textarea { color:#eef1f8; }
        .prompt-preview { color:#e5e9f2; background:#0c111a; border:1px solid #283244; border-radius:10px; line-height:1.7; padding:15px 17px; margin:7px 0 20px; }
        mark { background:#514a2d; color:#f5dc8e; padding:1px 4px; border-radius:4px; }
        .eyebrow-label { margin:14px 0 8px; font-size:9px; }
        .chip-row { display:flex; flex-wrap:wrap; gap:7px; margin-bottom:16px; }
        .word-chip { border:1px solid #4b402a; background:#29251d; color:#e5c987; padding:4px 9px; font-size:10px; border-radius:20px; }
        [data-testid="stRadio"] label { color:#dfe4ee; }
        [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p { color:#dfe4ee; }
        [data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input { background:#0d131d; border-color:#2b3547; color:#e9edf5; border-radius:9px; }
        [data-testid="stAlert"] { border-radius:10px; }
        .connection-card { display:flex; align-items:center; gap:13px; padding:17px 19px; margin:20px 0; background:#111923; border:1px solid #293346; border-radius:12px; }
        .paused-composer { display:flex; align-items:center; gap:10px; color:#aab3c4; background:#111722; border:1px solid #293346; border-radius:10px; padding:13px 15px; margin-top:20px; font-size:12px; }
        .connection-card .status-dot { width:9px; height:9px; flex-basis:9px; }
        .connection-card b { color:#e7ebf4; font-size:13px; }
        .connection-card .muted-copy { margin-top:4px; }
        .config-model-name { color:#efefff; font:700 25px 'Manrope',sans-serif; }
        .about-card { padding:28px; max-width:800px; }
        .about-mark { width:48px; height:48px; font-size:27px; margin-bottom:22px; }
        .about-card .panel-title { font-size:21px; }
        .about-card p { color:#a0aabd; font-size:13px; line-height:1.8; max-width:670px; }
        .about-principles { display:flex; flex-wrap:wrap; gap:8px; margin-top:20px; }
        .about-principles span { color:#bdb5ff; background:#201f38; border:1px solid #393654; padding:7px 10px; border-radius:20px; font-size:10px; }
        [data-testid="stMetric"] { background:#101621; border:1px solid #232c3b; border-radius:12px; padding:15px; }
        [data-testid="stMetricLabel"] { color:#939eb1; }
        [data-testid="stMetricValue"] { color:#eff1f8; }
        @media (max-width:900px) { [data-testid="stMainBlockContainer"] { padding:1.5rem 1.2rem 4rem; } .hero-panel { padding:28px 25px; } .hero-orb { right:-40px; opacity:.5; } }
        @media (max-width:650px) { .hero-orb { display:none; } .hero-panel { min-height:190px; } .page-title { font-size:27px!important; } }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
        :root {
          --bg:#0B1020; --sidebar:#10172A; --card:#151F35; --elevated:#1B2942;
          --border:#334155; --purple:#8B5CF6; --cyan:#38BDF8; --violet:#A78BFA;
          --white:#FFFFFF; --heading:#F8FAFC; --body:#E2E8F0; --secondary:#CBD5E1;
          --green:#4ADE80; --amber:#FBBF24; --coral:#FB7185; --link:#60A5FA;
        }
        html, body, [class*="css"] { font-family:'Inter', 'Manrope', sans-serif; }
        .stApp {
          color:var(--body);
          background:
            radial-gradient(ellipse at 74% -6%, #5939a41c 0, transparent 34%),
            radial-gradient(ellipse at 8% 44%, #1c6b8c0c 0, transparent 34%),
            var(--bg);
        }
        [data-testid="stHeader"] { background:#0B1020E8; }
        [data-testid="stSidebar"] { background:var(--sidebar); border-right:1px solid var(--border); }
        [data-testid="stMainBlockContainer"] { max-width:1480px; }
        .stApp h1,.stApp h2,.stApp h3,.stApp h4 {
          color:var(--white)!important; font-family:'Manrope','Inter',sans-serif!important;
          font-weight:700!important; letter-spacing:-.035em; line-height:1.2;
        }
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp [data-testid="stChatMessage"] p {
          color:var(--body); line-height:1.7;
          font-family:'Inter','Manrope',sans-serif!important;
        }
        .stApp [data-testid="stCaptionContainer"] p,
        .stApp .stCaption { color:var(--secondary)!important; font-size:12px; line-height:1.6; }
        .stApp label,.stApp [data-testid="stWidgetLabel"] { color:var(--secondary)!important; }
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stCaptionContainer"] p,
        .stApp label,.stApp input,.stApp textarea {
          font-family:'Inter','Manrope',sans-serif!important;
        }
        a,.stApp a { color:var(--link)!important; }
        .brand-lockup { padding-bottom:28px; }
        .brand-mark,.about-mark {
          color:var(--white); background:linear-gradient(145deg,#8B5CF6,#2563EB);
          border:1px solid #A78BFA; box-shadow:0 6px 25px #8B5CF644;
        }
        .brand-name { color:var(--white); font-size:18px; }
        .brand-caption { color:#67E8F9; font-size:10px; }
        .sidebar-label,.eyebrow-label { color:var(--cyan); font-size:11px; }
        .section-eyebrow { color:var(--violet); font-size:11px; letter-spacing:.15em; }
        [data-testid="stSidebar"] .stButton > button {
          color:var(--body); font-weight:600; font-size:14px; border-radius:10px;
          background:transparent; min-height:43px; transition:background .16s,border .16s,color .16s;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
          color:var(--white); background:var(--elevated); border-color:#52617A;
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
          color:var(--white); background:#29234B; border-color:#8B5CF6;
          box-shadow:inset 3px 0 #A78BFA;
        }
        .model-status-card { background:var(--card); border-color:var(--border); }
        .model-status-top { color:var(--cyan); font-size:10px; }
        .model-status-name { color:var(--white); font-size:14px; }
        .model-status-foot { color:var(--secondary); font-size:12px; }
        .status-dot.online { background:var(--green); box-shadow:0 0 12px #4ADE8080; }
        .status-dot.offline { background:var(--amber); box-shadow:0 0 10px #FBBF2460; }
        .hero-panel {
          min-height:252px; isolation:isolate; border-color:#465575;
          background:linear-gradient(110deg,#121a2d 0%,#151f35 55%,#11192a 100%);
          box-shadow:0 18px 55px #03071255;
        }
        .hero-copy { max-width:58%; }
        .hero-kicker { color:#67E8F9; font-size:11px; letter-spacing:.17em; }
        .hero-panel h1 { color:var(--white)!important; font-size:clamp(30px,3vw,40px); }
        .hero-panel .hero-tagline {
          color:#C4B5FD!important; font-size:16px; font-weight:700;
          letter-spacing:.005em; margin:0 0 7px;
        }
        .hero-panel .hero-description {
          color:var(--secondary)!important; font-size:14px; line-height:1.6;
        }
        .hero-image {
          position:absolute; z-index:-1; right:0; top:0; width:52%; height:100%;
          object-fit:cover; object-position:center; border-radius:0 18px 18px 0;
          mask-image:linear-gradient(90deg,transparent 0%,#000 24%);
        }
        .stButton > button {
          min-height:42px; border-radius:10px; font-weight:600; font-size:14px;
          color:var(--body); background:var(--elevated); border:1px solid #52617A;
          transition:transform .16s,background .16s,border-color .16s,box-shadow .16s;
        }
        .stButton > button:hover {
          color:var(--white); background:#243653; border-color:#7C8BA5;
          transform:translateY(-1px);
        }
        .stButton > button[kind="primary"] {
          color:var(--white); background:linear-gradient(110deg,#8B5CF6,#4F46E5);
          border:1px solid #A78BFA; box-shadow:0 6px 20px #7C3AED44;
        }
        .stButton > button[kind="primary"]:hover {
          color:var(--white); background:linear-gradient(110deg,#9B6AFF,#5C55F4);
          border-color:#C4B5FD; box-shadow:0 8px 26px #8B5CF655;
        }
        .stButton > button:focus-visible, a:focus-visible, input:focus-visible,
        textarea:focus-visible, [role="radio"]:focus-visible {
          outline:3px solid var(--cyan)!important; outline-offset:3px!important;
          box-shadow:0 0 0 4px #0B1020!important;
        }
        .st-key-cancel_pending_prompt button,
        .st-key-clear_user_preferences button,
        .st-key-clear_all_preferences button {
          color:#FFE4E8!important; background:#3A1D2B!important; border-color:#FB7185!important;
        }
        .st-key-cancel_pending_prompt button:hover,
        .st-key-clear_user_preferences button:hover,
        .st-key-clear_all_preferences button:hover { background:#612438!important; }
        .section-title,.panel-title,.interpretation-heading {
          color:var(--heading); font-family:'Manrope','Inter',sans-serif;
          font-weight:700; letter-spacing:-.02em;
        }
        .metric-card {
          position:relative; overflow:hidden; background:var(--card);
          border:1px solid var(--border); border-radius:15px; padding:18px 19px;
          box-shadow:0 8px 24px #02061730; transition:transform .18s,border-color .18s;
        }
        .metric-card:hover { transform:translateY(-2px); border-color:#64748B; }
        .metric-card:after {
          content:''; position:absolute; left:0; top:0; bottom:0; width:3px;
          background:var(--metric-accent);
        }
        .metric-card.accent-cyan { --metric-accent:var(--cyan); }
        .metric-card.accent-amber { --metric-accent:var(--amber); }
        .metric-card.accent-green { --metric-accent:var(--green); }
        .metric-card.accent-violet { --metric-accent:var(--violet); }
        .metric-head { color:var(--secondary); font-size:13px; }
        .metric-icon { color:var(--metric-accent); font-size:18px; }
        .metric-value { color:var(--white); font-size:31px; }
        .metric-caption { color:var(--secondary); font-size:12px; }
        .panel-title { color:var(--heading); font-size:17px; }
        .surface-card,.process-card { background:var(--card); border-color:var(--border); }
        .empty-activity { border-radius:13px; }
        .muted-copy,.empty-copy { color:var(--secondary)!important; font-size:13px; line-height:1.7; }
        .activity-prompt { color:var(--body); font-size:13px; }
        .activity-time { color:var(--secondary); font-size:11px; }
        .activity-status { font-size:11px; }
        .activity-status.success { color:var(--green); background:#123022; border:1px solid #266642; }
        .activity-status.warning { color:var(--amber); background:#342812; border:1px solid #765923; }
        .activity-status.error { color:var(--coral); background:#351B29; border:1px solid #79364B; }
        .process-step b { color:var(--white); font-size:14px; }
        .process-step p { color:var(--secondary)!important; font-size:13px; }
        .step-index { color:var(--cyan); font-size:13px; }
        .page-title { color:var(--white)!important; font-size:34px!important; }
        .page-subtitle { color:var(--secondary)!important; font-size:15px; line-height:1.65; }
        .empty-state { background:linear-gradient(145deg,#151F35,#111A2D); border-color:#52617A; }
        .empty-title { color:var(--white); font-size:18px; }
        .empty-orbit { color:var(--white); border-color:var(--violet); background:#28204B; }
        [data-testid="stChatMessage"] { border-color:var(--border); background:var(--card); }
        [data-testid="stChatInput"] {
          background:var(--card); border:1px solid #52617A; border-radius:13px;
          box-shadow:0 8px 30px #03071255;
        }
        [data-testid="stChatInput"] textarea,
        [data-testid="stTextArea"] textarea,
        [data-testid="stTextInput"] input {
          color:var(--white)!important; caret-color:var(--cyan); background:#111A2D;
          border-color:#52617A; font-size:14px;
        }
        textarea::placeholder,input::placeholder { color:var(--secondary)!important; opacity:1; }
        .ambiguity-warning {
          display:flex; align-items:flex-start; gap:13px; padding:16px 18px;
          margin:16px 0 20px; border:1px solid #A87520; border-radius:12px;
          background:linear-gradient(100deg,#342812,#231D18);
        }
        .warning-symbol {
          display:grid; place-items:center; flex:0 0 27px; height:27px;
          color:#1A1307; background:var(--amber); border-radius:50%;
          font-weight:800; font-size:16px;
        }
        .ambiguity-warning b { color:var(--amber); font-size:15px; }
        .ambiguity-warning p { color:#FDECC8!important; margin:4px 0 0; font-size:13px; }
        .feedback {
          display:flex; align-items:flex-start; gap:11px; padding:13px 15px;
          margin:10px 0; border:1px solid; border-radius:11px;
          font-size:13px; font-weight:600; line-height:1.6;
        }
        .feedback-symbol {
          display:grid; place-items:center; flex:0 0 23px; height:23px;
          border-radius:50%; font-size:14px; font-weight:800;
        }
        .feedback-success { color:#D1FAE5; background:#123022; border-color:#266642; }
        .feedback-success .feedback-symbol { color:#052E16; background:var(--green); }
        .feedback-warning { color:#FEF3C7; background:#342812; border-color:#A87520; }
        .feedback-warning .feedback-symbol { color:#1A1307; background:var(--amber); }
        .feedback-error { color:#FFE4E8; background:#351B29; border-color:#A7425B; }
        .feedback-error .feedback-symbol { color:#3F0B1C; background:var(--coral); }
        .interpretation-heading { color:var(--heading); margin:18px 0 12px; font-size:16px; }
        .interpretation-card {
          min-height:112px; padding:17px 18px; margin:8px 0 4px;
          background:var(--card); border:1px solid var(--border);
          border-radius:13px; transition:background .16s,border-color .16s,box-shadow .16s;
        }
        .interpretation-card.selected {
          background:linear-gradient(130deg,#28234b,#17283c);
          border:1px solid var(--violet);
          box-shadow:0 0 0 1px #A78BFA55,0 8px 22px #8B5CF622;
        }
        .interpretation-card-title { color:var(--white); font-size:15px; font-weight:700; }
        .interpretation-card-description { color:var(--secondary); font-size:13px; line-height:1.65; margin-top:7px; }
        .suggestion-badge {
          display:inline-block; color:#BAE6FD; background:#123149; border:1px solid #25638A;
          border-radius:20px; padding:4px 8px; margin:-2px 0 9px;
          font-size:10px; font-weight:700; letter-spacing:.06em;
        }
        .prompt-preview { color:var(--body); background:#10172A; border-color:var(--border); }
        mark { color:#F5E7FF; background:#5B21B6; }
        .word-chip { color:#FDE68A; background:#342812; border-color:#A87520; font-size:11px; }
        .eyebrow-label { color:var(--amber); }
        .paused-composer { color:var(--secondary); background:var(--card); border-color:var(--border); font-size:13px; }
        [data-testid="stAlert"] {
          color:var(--body); background:var(--card); border:1px solid var(--border);
          border-radius:12px;
        }
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p { color:var(--body)!important; }
        [data-testid="stSpinner"] p { color:var(--cyan)!important; font-weight:600; }
        [data-testid="stSpinner"] svg { color:var(--violet)!important; }
        .connection-card { background:var(--card); border-color:var(--border); }
        .connection-card b { color:var(--white); font-size:15px; }
        .connection-card .muted-copy { color:var(--secondary)!important; font-size:13px; }
        .config-model-name { color:var(--white); }
        .about-card {
          display:flex; align-items:center; justify-content:space-between; gap:24px;
          max-width:none; padding:28px; background:var(--card); border-color:var(--border);
        }
        .about-copy { flex:1 1 54%; }
        .about-mark { margin-bottom:18px; }
        .about-card .panel-title { color:var(--white); font-size:24px; line-height:1.35; }
        .about-card .panel-title span { color:var(--violet); }
        .about-card p { color:var(--body)!important; font-size:14px; line-height:1.8; }
        .about-tagline { color:var(--cyan); font-size:13px; font-weight:700; margin-top:17px; }
        .about-principles span {
          color:#EDE9FE; background:#29234B; border-color:#6D5AC5;
          padding:8px 11px; font-size:11px;
        }
        .about-art {
          width:42%; max-height:310px; object-fit:cover; object-position:center;
          border:1px solid #52617A; border-radius:13px; box-shadow:0 12px 30px #02061755;
        }
        [data-testid="stMetric"] { background:var(--card); border-color:var(--border); }
        [data-testid="stMetricLabel"] { color:var(--secondary)!important; }
        [data-testid="stMetricValue"] { color:var(--white)!important; }
        [data-testid="stTable"],[data-testid="stDataFrame"] { color:var(--body); }
        @media (max-width:900px) {
          [data-testid="stMainBlockContainer"] { padding:1.5rem 1.2rem 4rem; }
          .hero-panel { padding:28px 25px; }
          .hero-copy { max-width:65%; }
          .hero-image { width:48%; }
          .about-art { width:40%; }
        }
        @media (max-width:650px) {
          .hero-panel { min-height:215px; padding:25px 20px; }
          .hero-copy { max-width:100%; }
          .hero-image { width:100%; opacity:.3; mask-image:linear-gradient(90deg,transparent,#000); }
          .hero-panel h1 { font-size:29px; }
          .hero-panel .hero-tagline { font-size:14px; }
          .page-title { font-size:28px!important; }
          .about-card { flex-direction:column; align-items:stretch; padding:21px; }
          .about-art { width:100%; max-height:220px; }
          .stHorizontalBlock:has(.interpretation-card) { flex-wrap:wrap; }
          .stHorizontalBlock:has(.interpretation-card) > [data-testid="column"] { min-width:100%!important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    init_state()
    engine = get_engine()
    inject_styles()
    render_sidebar(engine)

    if st.session_state.pending_ambiguity and (
        st.session_state.active_page != "AI Prompt Analyzer"
    ):
        render_feedback(
            "A prompt is paused for your confirmation. Resolve it before opening another workspace.",
            "warning",
        )
        if st.button("Return to the prompt analyzer", type="primary"):
            st.session_state.active_page = "AI Prompt Analyzer"
            st.rerun()
        return

    page = st.session_state.active_page
    if page == "Dashboard":
        render_dashboard(engine)
    elif page == "AI Prompt Analyzer":
        render_analyzer(engine)
    elif page == "Knowledge Intelligence":
        render_knowledge_workspace(engine)
    elif page == "Detection History":
        render_history()
    elif page == "User Preferences":
        render_preferences(engine)
    elif page == "Model Configuration":
        render_model_configuration(engine)
    else:
        render_about()


if __name__ == "__main__":
    main()
