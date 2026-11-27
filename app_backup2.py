"""Streamlit UI for zeroVague - Context-Aware Ambiguity Firewall for LLMs.

Key UX/safety decisions:
- Never auto-execute ambiguous prompts. The user must explicitly confirm intent.
- Preferences are suggestions only; they preselect/highlight an option but do not
  bypass confirmation.
- All API/model failures are surfaced as UI errors, never uncaught crashes.
"""

from __future__ import annotations

import html
import re
from typing import Dict, Any

import streamlit as st
from dotenv import load_dotenv

from engine import AmbiguityFirewallEngine, Interpretation


# Load .env early so OPENAI_API_KEY / OPENAI_BASE_URL / MODEL_NAME are available.
load_dotenv()


# -----------------------------
# App configuration
# -----------------------------


st.set_page_config(
    page_title="zeroVague - Ambiguity Firewall",
    page_icon="🛡️",
    layout="wide",
)

# Simple cost/savings assumptions for hackathon demo metrics.
# These are estimates, not billing-accurate measurements.
ESTIMATED_TOKENS_SAVED_PER_CLARIFICATION = 500
ESTIMATED_COMPUTE_SECONDS_SAVED_PER_CLARIFICATION = 2.0


@st.cache_resource
def get_engine() -> AmbiguityFirewallEngine:
    """Cache engine/resource clients across Streamlit reruns."""
    return AmbiguityFirewallEngine()


def init_state() -> None:
    """Initialize session state keys used across reruns."""
    defaults = {
        "messages": [],  # Chat history: {role, content, meta}
        "pending_ambiguity": None,  # Active ambiguity requiring confirmation
        "metrics": {
            "clarifications_confirmed": 0,
            "tokens_saved": 0,
            "compute_seconds_saved": 0.0,
        },
        "user_id": "demo_user",
        "chat_input_seed": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def highlight_confusing_words(text: str, confusing_words: list[str]) -> str:
    """Render prompt with confusing words highlighted in yellow.

    We escape HTML first to prevent injection, then apply case-insensitive
    highlighting for the detected words/phrases.
    """
    escaped = html.escape(text)
    # Sort longer phrases first so "remaining stock" is highlighted before "stock".
    words = [w for w in confusing_words if isinstance(w, str) and w.strip()]
    words = sorted(set(words), key=len, reverse=True)
    for word in words:
        pattern = re.compile(re.escape(html.escape(word)), flags=re.IGNORECASE)

        def repl(match: re.Match[str]) -> str:
            return (
                "<mark style='background:#fff59d; color:#111; padding:0 2px; "
                "border-radius:3px; font-weight:600;'>"
                f"{match.group(0)}</mark>"
            )

        escaped = pattern.sub(repl, escaped)
    return escaped.replace("\n", "<br>")


def add_assistant_message(content: str, meta: Dict[str, Any] | None = None) -> None:
    st.session_state.messages.append({"role": "assistant", "content": content, "meta": meta or {}})


def add_user_message(content: str) -> None:
    st.session_state.messages.append({"role": "user", "content": content})


def resolve_ambiguity(engine: AmbiguityFirewallEngine, interpretation: Interpretation, source: str) -> None:
    """Persist preference, generate answer, and update metrics after confirmation."""
    pending = st.session_state.pending_ambiguity
    if not pending:
        return

    original_prompt = pending["result"]["original_prompt"]
    confusing_words = pending["result"].get("confusing_words", [])

    # Save user choice as preference memory. This is only a future suggestion.
    try:
        engine.update_user_preference(
            user_id=st.session_state.user_id,
            original_prompt=original_prompt,
            confusing_words=confusing_words,
            interpretation=interpretation,
        )
    except Exception as exc:
        add_assistant_message(f"⚠️ Preference could not be saved: {exc}")

    rewritten = interpretation.rewritten_prompt.strip() or original_prompt
    add_assistant_message(
        f"**Rewritten Intent ({source}):** {rewritten}",
        meta={"type": "rewrite"},
    )

    with st.spinner("Generating confirmed answer..."):
        response = engine.generate_final_answer(rewritten)

    if response.get("ok") == "true":
        add_assistant_message(response.get("answer", ""))
        # Metrics reflect avoided guesswork because user confirmed intent.
        st.session_state.metrics["clarifications_confirmed"] += 1
        st.session_state.metrics["tokens_saved"] += ESTIMATED_TOKENS_SAVED_PER_CLARIFICATION
        st.session_state.metrics["compute_seconds_saved"] += ESTIMATED_COMPUTE_SECONDS_SAVED_PER_CLARIFICATION
    else:
        add_assistant_message(
            "❌ I couldn't generate the final answer. "
            f"{response.get('error', 'Unknown error.')}\n\n"
            "Please check your API key/model settings and try confirming again."
        )

    st.session_state.pending_ambiguity = None


def handle_new_prompt(engine: AmbiguityFirewallEngine, prompt: str) -> None:
    """Run ambiguity detection and either block for confirmation or answer clear prompts."""
    prompt = prompt.strip()
    if not prompt:
        return

    add_user_message(prompt)

    with st.spinner("Analyzing prompt for ambiguity..."):
        result = engine.detect_ambiguity(prompt, user_id=st.session_state.user_id)

    result_dict = result.to_dict()
    if result.error:
        add_assistant_message(
            "⚠️ Ambiguity analysis encountered an issue: "
            f"{result.error}\n\n"
            "I did not execute the prompt automatically. Please retry or check configuration."
        )
        return
    if result.is_ambiguous:
        # Reset selection state for the new ambiguous prompt.
        st.session_state["pending_interpretation_choice"] = None
        st.session_state["selected_interpretation_details"] = ""

        # Wait for the user's interpretation and clarification.
        st.session_state.pending_ambiguity = {
            "result": result_dict,
            "manual_text": "",
            "selected_interpretation_id": None,
        }

        add_assistant_message(
            "🛑 Ambiguity detected. I need your confirmation before executing this prompt.",
            meta={"type": "ambiguity_detected"},
        )
        return
        add_assistant_message(
            "🛑 Ambiguity detected. I need your confirmation before executing this prompt.",
            meta={"type": "ambiguity_detected"},
        )
        return

    # Clear prompts can proceed, but we still handle generation failures gracefully.
    with st.spinner("Generating answer..."):
        response = engine.generate_final_answer(prompt)
    if response.get("ok") == "true":
        add_assistant_message(response.get("answer", ""))
    else:
        add_assistant_message(
            "❌ Prompt was clear, but answer generation failed: "
            f"{response.get('error', 'Unknown error.')}"
        )


def render_pending_ambiguity(engine: AmbiguityFirewallEngine) -> None:
    """Render confirmation UI for the active ambiguous prompt."""
    pending = st.session_state.pending_ambiguity
    if not pending:
        return

    result = pending["result"]
    interpretations = result.get("interpretations", [])
    confusing_words = result.get("confusing_words", [])
    suggestion = result.get("suggested_preference")

    st.warning("Ambiguous prompt detected. Confirmation is required before execution.", icon="🛡️")

    with st.container(border=True):
        st.markdown("### Confirm Intent")
        st.markdown("**Original prompt:**")
        st.markdown(
            f"<div style='padding:12px;border-radius:8px;border:1px solid #ddd;'>"
            f"{highlight_confusing_words(result.get('original_prompt', ''), confusing_words)}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("**Literal meaning:**")
        st.write(result.get("literal_meaning", "Not available."))

        st.markdown("**Words/phrases causing ambiguity:**")
        if confusing_words:
            st.write(", ".join(f"`{w}`" for w in confusing_words))
        else:
            st.write("No specific words identified.")

        if suggestion:
            st.info(
                f"Suggested based on history (not auto-applied): **{suggestion.get('label')}**. "
                f"{suggestion.get('reason', '')} "
                "Please confirm your intended meaning.",
                icon="💡",
            )

        st.markdown("**Possible interpretations (choose one):**")

# Convert the model's interpretation data into Python objects.
interp_objects = [
    Interpretation(**item)
    for item in interpretations
]

# Create a lookup using interpretation IDs.
interp_by_id = {
    interp.id: interp
    for interp in interp_objects
}

selected_id = pending.get("selected_interpretation_id")

# STAGE 1: Let the user choose an interpretation.
if not selected_id:

    choice = st.radio(
        "What did you mean?",
        options=[interp.id for interp in interp_objects],
        format_func=lambda interp_id: interp_by_id[interp_id].label,
        index=None,
        key="pending_interpretation_choice",
    )

    # Display the description of the currently selected option.
    if choice:
        selected_interp = interp_by_id[choice]
        st.caption(selected_interp.description)

        is_suggested = bool(
            suggestion
            and suggestion.get("interpretation_id") == choice
        )

        if is_suggested:
            st.info("This interpretation matches a previous preference.")

    if st.button(
        "Continue with selected meaning",
        use_container_width=True,
        key="continue_selected_interpretation",
    ):
        if not choice:
            st.error("Please select an interpretation first.")
        else:
            pending["selected_interpretation_id"] = choice
            st.rerun()

# STAGE 2: Ask for the missing details.
else:

    selected_interp = interp_by_id.get(selected_id)

    if selected_interp is None:
        st.error("The selected interpretation is unavailable.")
        pending["selected_interpretation_id"] = None
        st.rerun()

    st.success(f"Selected meaning: {selected_interp.label}")

    st.write(selected_interp.description)

    st.markdown("**Please provide the missing details:**")

    clarification = st.text_area(
        "Additional details",
        key="selected_interpretation_details",
        placeholder=(
            "Explain exactly what you want. "
            "For rearranging sections, specify the sections "
            "and their desired order."
        ),
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "Confirm and generate answer",
            use_container_width=True,
            key="confirm_selected_interpretation",
        ):
            clarification = clarification.strip()

            if not clarification:
                st.error("Please provide the missing details first.")
            else:
                confirmed_interp = Interpretation(
                    id=selected_interp.id,
                    label=selected_interp.label,
                    description=selected_interp.description,
                    rewritten_prompt=(
                        f"{selected_interp.rewritten_prompt}\n\n"
                        f"Additional details supplied by the user: "
                        f"{clarification}"
                    ),
                )

                resolve_ambiguity(
                    engine,
                    confirmed_interp,
                    source="selected interpretation with clarification",
                )

                st.rerun()

    with col2:
        if st.button(
            "Choose a different meaning",
            use_container_width=True,
            key="change_selected_interpretation",
        ):
            pending["selected_interpretation_id"] = None
            st.session_state["pending_interpretation_choice"] = None
            st.rerun()

        st.markdown("**Or manually explain your intention:**")
        manual = st.text_area(
            "Manual clarification",
            key="manual_clarification_text",
            placeholder="Explain exactly what you meant...",
            label_visibility="collapsed",
        )
        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("Confirm manual intention", use_container_width=True):
                manual_text = manual.strip()
                if not manual_text:
                    st.error("Please enter your intended meaning before confirming.")
                else:
                    manual_interp = Interpretation(
                        id="manual_clarification",
                        label="Manual clarification",
                        description="User manually clarified intent.",
                        rewritten_prompt=f"{result.get('original_prompt', '')}\n\nUser clarification: {manual_text}",
                    )
                    resolve_ambiguity(engine, manual_interp, source="manual clarification")
                    st.rerun()
        with col2:
            if st.button("Cancel pending prompt", use_container_width=True):
                st.session_state.pending_ambiguity = None
                add_assistant_message("Pending ambiguous prompt was cancelled. No prompt was executed.")
                st.rerun()


def render_sidebar(engine: AmbiguityFirewallEngine) -> None:
    with st.sidebar:
        st.title("zeroVague")
        st.caption("Context-aware ambiguity firewall")

        st.subheader("Demo Presets")
        if st.button("Demo 1 (Campus): Change section", use_container_width=True):
            st.session_state.chat_input_seed = "I want to change my section."
        if st.button("Demo 2 (Supply Chain): Allocate stock", use_container_width=True):
            st.session_state.chat_input_seed = "Allocate the remaining stock."

        if st.session_state.chat_input_seed:
            st.info(f"Preset ready: {st.session_state.chat_input_seed}")
            if st.button("Use preset now", use_container_width=True):
                if st.session_state.pending_ambiguity:
                    st.warning("Resolve the pending ambiguity before using a preset.")
                else:
                    preset = st.session_state.chat_input_seed
                    st.session_state.chat_input_seed = ""
                    handle_new_prompt(engine, preset)
                    st.rerun()

        st.divider()
        st.subheader("Developer Dashboard")
        m = st.session_state.metrics
        st.metric("Clarifications Confirmed", m["clarifications_confirmed"])
        st.metric("Estimated API Tokens Saved", m["tokens_saved"])
        st.metric("Estimated Compute Time Saved (s)", f"{m['compute_seconds_saved']:.1f}")
        st.caption(
            "Savings are estimates based on avoided ambiguous/hallucinated turns."
        )

        st.divider()
        st.subheader("Preferences")
        st.text_input("User ID", key="user_id", help="Used to store preference suggestions.")
        if st.button("Clear preferences for this user", use_container_width=True):
            try:
                engine.clear_preferences(st.session_state.user_id)
                st.success("User preferences cleared.")
            except Exception as exc:
                st.error(f"Could not clear preferences: {exc}")
        if st.button("Clear all preferences", use_container_width=True):
            try:
                engine.clear_preferences(None)
                st.success("All preferences cleared.")
            except Exception as exc:
                st.error(f"Could not clear preferences: {exc}")

        st.divider()
        st.subheader("Configuration")
        st.caption(
            "Set OPENAI_API_KEY and optionally OPENAI_BASE_URL and MODEL_NAME in a .env file."
        )


def render_chat() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def main() -> None:
    init_state()
    engine = get_engine()

    st.title("🛡️ zeroVague")
    st.caption(
        "Intercept ambiguous prompts before execution. Confirm intent, then generate."
    )

    render_sidebar(engine)
    render_chat()

    # Show pending confirmation UI before accepting a new prompt.
    render_pending_ambiguity(engine)

    # Halt new execution while an ambiguous prompt is awaiting confirmation.
    if st.session_state.pending_ambiguity:
        st.chat_input("Confirm the pending ambiguous prompt above before submitting a new one.", disabled=True)
    else:
        prompt = st.chat_input("Enter a prompt. Ambiguous prompts will require confirmation.")
        if prompt:
            handle_new_prompt(engine, prompt)
            st.rerun()


if __name__ == "__main__":
    main()
