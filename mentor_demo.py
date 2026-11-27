"""Standalone mentor demo for zeroVague's three AI workspaces."""

from __future__ import annotations

import base64
import html
import json
import logging
import math
import os
import re
import sqlite3
import urllib.error
import urllib.request
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from chat_history import (
    DEFAULT_HISTORY_PATH,
    archive_current_chat,
    chat_history_label,
    clear_chat_history as clear_agent_chat_history,
    format_chat_timestamp,
    load_chat_history,
    restore_chat,
    start_new_chat,
)
from engine import AmbiguityFirewallEngine, Interpretation
from inventory_intelligence import (
    InventoryDecisionPack,
    build_inventory_decision_pack,
    validate_action_proposal,
)
from inventory_store import InventoryStore, InventoryStoreError, StaleProposalError
from knowledge_intelligence import (
    KnowledgeDecisionPack,
    KnowledgeGenerationError,
    KnowledgeSourceError,
    SourceDocument,
    build_knowledge_decision_pack,
    knowledge_pack_to_markdown,
    parse_source_bytes,
    parse_source_document,
)
from wikimedia_images import search_wikimedia_images


LOGGER = logging.getLogger(__name__)
CHAT_HISTORY_PATH = DEFAULT_HISTORY_PATH

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

st.set_page_config(
    page_title="zeroVague Mentor Demo",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


REORDER_POLICY = {
    "KB-204": (24, 45),
    "DK-118": (22, 40),
    "WC-330": (18, 30),
    "ST-052": (10, 20),
    "CB-009": (15, 50),
    "HB-415": (12, 24),
    "HS-071": (16, 30),
}


@st.cache_resource
def get_engine() -> AmbiguityFirewallEngine:
    return AmbiguityFirewallEngine()


@st.cache_resource
def get_inventory_store() -> InventoryStore:
    return InventoryStore(os.getenv("ZEROVAGUE_INVENTORY_DB"))


@st.cache_data(ttl=900, show_spinner=False)
def cached_wikimedia_search(subject: str) -> dict[str, Any]:
    return search_wikimedia_images(subject)


@st.cache_data(ttl=15, show_spinner=False)
def check_ollama_connection(base_url: str) -> tuple[bool, list[str]]:
    host = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    request = urllib.request.Request(
        f"{host}/api/tags",
        headers={"Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=1.5) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False, []

    raw_models = data.get("models", []) if isinstance(data, dict) else []
    model_names = [
        str(item.get("name", "")).strip()
        for item in raw_models
        if isinstance(item, dict) and item.get("name")
    ]
    return True, model_names


def get_ollama_status() -> tuple[bool, list[str]]:
    base_url = (
        os.getenv("OLLAMA_HOST")
        or os.getenv("OPENAI_BASE_URL")
        or "http://localhost:11434"
    )
    return check_ollama_connection(base_url)


def display_model_name(model: str) -> str:
    if model.strip().lower() in {"gemma3:4b", "gemma3:4b-it"}:
        return "Gemma 3 4B"
    return model.strip() or "Not configured"


def init_state() -> None:
    defaults = {
        "mentor_pending_intent": None,
        "mentor_proposal": None,
        "mentor_proposal_error": None,
        "mentor_result": None,
        "mentor_images": None,
        "mentor_action_history": [],
        "mentor_chat_history": load_chat_history(CHAT_HISTORY_PATH),
        "mentor_chat_id": uuid.uuid4().hex,
        "mentor_chat_reset_pending": False,
        "mentor_restore_chat_pending": None,
        "mentor_knowledge_result": "",
        "knowledge_pending_intent": None,
        "knowledge_decision_pack": None,
        "inventory_analysis_pending": None,
        "inventory_analysis_pack": None,
        "inventory_pending": None,
        "inventory_flash": None,
        "inventory_registration_token": uuid.uuid4().hex,
        "inventory_allocation_preview": None,
        "active_workspace": "Dashboard",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_notice(message: str, kind: str) -> None:
    variants = {
        "success": ("✓", "status"),
        "warning": ("!", "status"),
        "error": ("×", "alert"),
    }
    symbol, role = variants[kind]
    st.markdown(
        f'<div class="notice notice-{kind}" role="{role}">'
        f'<span class="notice-icon">{symbol}</span>'
        f'<span>{html.escape(message)}</span></div>',
        unsafe_allow_html=True,
    )


def ensure_model_available(connected: bool) -> bool:
    if connected:
        return True
    render_notice(
        "Ollama is not reachable. Start Ollama and check its configured local endpoint before using AI features.",
        "warning",
    )
    return False


_ACTION_VERBS = (
    r"send|email|submit|post|publish|upload|update|modify|edit|change|delete|remove|"
    r"approve|allocate|release|transfer|purchase|order|book|schedule|pay|contact|"
    r"notify|assign|reserve|cancel|execute|reorder"
)
_ACTION_DIRECTIVE = re.compile(
    rf"^\s*(?:(?:please|kindly)\s+)?"
    rf"(?:(?:can|could|would)\s+you\s+(?:please\s+)?|"
    rf"i\s+(?:need|want)\s+(?:you\s+to|to)\s+)?"
    rf"(?:{_ACTION_VERBS})\b",
    re.IGNORECASE,
)
_FOLLOW_ON_ACTION = re.compile(
    rf"\b(?:and|then|also)\s+(?:please\s+)?(?:{_ACTION_VERBS})\b",
    re.IGNORECASE,
)
_NEGATED_ACTION = re.compile(
    rf"\b(?:do\s+not|don't|never|not\s+to|without|no\s+need\s+to)\s+"
    rf"(?:actually\s+)?(?:{_ACTION_VERBS})\b",
    re.IGNORECASE,
)
_INVENTORY_TERMS = re.compile(
    r"\b(?:inventory|stock|shortage|reorder|warehouse|sku|supply|on.hand|"
    r"allocation|allocate|reservation|registered demand|available stock)\b",
    re.IGNORECASE,
)


def classify_agent_task(original_request: str, confirmed_intent: str = "") -> str:
    """Return 'action' only for direct requests to change or contact something."""
    combined = _NEGATED_ACTION.sub("", f"{original_request}\n{confirmed_intent}")
    segments = re.split(r"[\n.;]+", combined)
    for segment in segments:
        cleaned = re.sub(
            r"^\s*(?:the user is asking to|the user wants to|"
            r"user clarification:|confirmed clarification:|"
            r"additional details supplied by the user:)\s*",
            "",
            segment,
            flags=re.IGNORECASE,
        )
        if _ACTION_DIRECTIVE.search(cleaned) or _FOLLOW_ON_ACTION.search(cleaned):
            return "action"
        if re.match(
            r"^\s*(?:please\s+)?(?:create|raise|issue)\s+(?:a|an|the\s+)?"
            r"(?:purchase order|po|invoice|booking|ticket)\b",
            cleaned,
            re.IGNORECASE,
        ):
            return "action"
    return "answer"


def is_inventory_request(text: str) -> bool:
    return bool(_INVENTORY_TERMS.search(text))


def build_reorder_recommendations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    recommendations = []
    for row in rows:
        reorder_point, target_stock = REORDER_POLICY.get(
            row["product_id"],
            (
                math.ceil(row["daily_demand"] * row["lead_time_days"]),
                math.ceil(row["daily_demand"] * row["lead_time_days"] * 1.5),
            ),
        )
        days_cover = row["days_of_cover"]
        if days_cover is not None and days_cover < row["lead_time_days"]:
            status = "Shortage risk"
        elif row["available_stock"] <= reorder_point:
            status = "Reorder soon"
        else:
            status = "Healthy"
        recommendations.append({
            "product_name": row["product_name"],
            "product_id": row["product_id"],
            "available_stock": row["available_stock"],
            "days_of_cover": days_cover if days_cover is not None else "—",
            "lead_time_days": row["lead_time_days"],
            "reorder_point": reorder_point,
            "suggested_replenishment": (
                max(0, target_stock - row["available_stock"])
                if status != "Healthy" else 0
            ),
            "status": status,
        })
    recommendations.sort(
        key=lambda item: (
            0 if item["status"] == "Shortage risk" else
            1 if item["status"] == "Reorder soon" else 2,
            item["product_name"],
        )
    )
    return recommendations


def build_inventory_answer(store: InventoryStore, request: str) -> str:
    rows = store.list_inventory()
    if not rows:
        return "The synthetic inventory ledger contains no active products."

    sku_match = re.search(r"\b[A-Z]{2}-\d{3}\b", request.upper())
    if sku_match:
        sku = sku_match.group(0)
        row = next((item for item in rows if item["product_id"] == sku), None)
        if row is None:
            return f"No active synthetic product was found for SKU {sku}."
        return (
            f"### {row['product_name']} · {sku}\n\n"
            f"- Verified physical stock: **{row['physical_stock']}**\n"
            f"- Available stock after commitments: **{row['available_stock']}**\n"
            f"- Reserved stock: **{row['reserved_stock']}**\n"
            f"- Registered demand: **{row['registered_demand']}** "
            f"(unallocated: **{row['unallocated_demand']}**)\n"
            f"- Current shortage: **{row['shortage_quantity']}**; "
            f"confirmed incoming: **{row['confirmed_incoming']}**\n\n"
            "These values are read from the synthetic SQLite inventory ledger."
        )

    recommendations = build_reorder_recommendations(rows)
    reorder_items = [
        item for item in recommendations if item["status"] != "Healthy"
    ]
    reorder_summary = (
        ", ".join(
            f"{item['product_id']} ({item['status'].lower()}, "
            f"suggested replenishment {item['suggested_replenishment']})"
            for item in reorder_items
        )
        if reorder_items
        else "none; all tracked products are healthy under the configured reorder rules"
    )
    physical = sum(row["physical_stock"] for row in rows)
    available = sum(row["available_stock"] for row in rows)
    reserved = sum(row["reserved_stock"] for row in rows)
    demand = sum(row["registered_demand"] for row in rows)
    unallocated = sum(row["unallocated_demand"] for row in rows)
    shortage = sum(row["shortage_quantity"] for row in rows)
    facts = [
        f"The ledger tracks **{len(rows)} synthetic products**; verified physical stock totals **{physical} units**.",
        f"**{available} units** are currently available after active commitments; **{reserved} units** are reserved.",
        f"Registered demand totals **{demand} units**, including **{unallocated} units** not yet allocated.",
        f"Current unallocated shortage is **{shortage} units**; unconfirmed incoming supply is not counted as available.",
        f"Reorder signals: {reorder_summary}.",
    ]
    count_match = re.search(r"\b([1-9]\d?)\s+bullet", request, re.IGNORECASE)
    requested_count = min(int(count_match.group(1)), len(facts)) if count_match else len(facts)
    return (
        f"### Synthetic inventory snapshot · {date.today().isoformat()}\n\n"
        + "\n".join(f"- {fact}" for fact in facts[:requested_count])
        + "\n\nAll quantities are calculated from the demo's synthetic SQLite ledger."
    )


def build_allocation_answer(store: InventoryStore, request: str) -> str:
    sku_match = re.search(r"\b[A-Z]{2}-\d{3}\b", request.upper())
    date_match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", request)
    if not sku_match or not date_match:
        missing = []
        if not sku_match:
            missing.append("a product SKU")
        if not date_match:
            missing.append("a distribution date")
        return (
            "### Allocation preview not run\n\n"
            f"Please provide {' and '.join(missing)}. Allocation also requires registered "
            "customer demand and a manager-configured policy; if using PRIORITY, the "
            "manager must define what priority means. Use **Smart Inventory → Allocation "
            "& reservations** to review the ledger-backed preview. No reservation or "
            "external action was created."
        )

    sku = sku_match.group(0)
    distribution_date = date_match.group(0)
    try:
        window = store.get_window(distribution_date)
        if window is None:
            return (
                f"No allocation preview was run: distribution window {distribution_date} "
                "is not configured. Configure its policy in Smart Inventory first. "
                "No reservation or external action was created."
            )
        if window["allocation_policy"] == "PRIORITY" and not window["priority_definition"].strip():
            return (
                "No allocation preview was run because the configured PRIORITY policy "
                "has no definition. Clarify and save the manager-reviewed priority rule "
                "in Smart Inventory first. No reservation was created."
            )
        preview = store.allocation_preview(sku, distribution_date)
    except InventoryStoreError as exc:
        return f"Allocation preview could not be calculated from the inventory ledger: {exc}"

    lines = preview["lines"]
    if lines:
        allocation_rows = "\n".join(
            f"- {line['customer_name']} ({line['customer_id']}): "
            f"**{line['allocate_quantity']}** allocated; "
            f"{line['unfulfilled_quantity']} remains waiting"
            for line in lines
        )
    else:
        allocation_rows = "No active registered demand exists for this product and date."
    priority_detail = (
        f"- Priority definition: {window['priority_definition']}\n"
        if preview["policy"] == "PRIORITY"
        else ""
    )
    return (
        f"### Read-only allocation preview · {sku} · {distribution_date}\n\n"
        f"- Manager-configured policy: **{preview['policy']}**\n"
        f"{priority_detail}"
        f"- Available stock at preview: **{preview['available_at_preview']} units**\n"
        f"- Proposed allocation: **{preview['total_allocated']} units**\n"
        f"- Remaining waiting demand: **{preview['total_waiting']} units**\n\n"
        f"{allocation_rows}\n\n"
        "This is calculated from registered demand and the SQLite ledger. It is only a "
        "preview; a manager must approve the PS-2 allocation workflow before any demo "
        "reservation is recorded."
    )


def generate_actual_answer(
    engine: AmbiguityFirewallEngine,
    original_request: str,
    confirmed_intent: str,
    store: InventoryStore | None = None,
) -> tuple[str, str, str]:
    """Generate the requested answer independently from any action proposal."""
    task_type = classify_agent_task(original_request, confirmed_intent)
    inventory_request = is_inventory_request(
        f"{original_request}\n{confirmed_intent}"
    )
    if store and inventory_request:
        try:
            answer = (
                build_allocation_answer(store, f"{original_request}\n{confirmed_intent}")
                if task_type == "action"
                and re.search(r"\ballocat(?:e|ion)\b", original_request, re.IGNORECASE)
                else build_inventory_answer(
                    store,
                    f"{original_request}\n{confirmed_intent}",
                )
            )
        except (InventoryStoreError, sqlite3.Error) as exc:
            return "", f"Inventory answer could not be read from the demo ledger: {exc}", ""
        return answer, "", "Synthetic SQLite inventory ledger"

    prompt = (
        "Generate the actual answer or requested draft now; do not return only a plan "
        "or a proposed action. Use the confirmed intent below. If the request asks for "
        "an email, report, or other deliverable, write its usable draft content. "
        "Never send, submit, publish, purchase, update, delete, or execute anything. "
        "Do not claim to have searched live sources. Avoid unsupported current prices, "
        "availability, or specifications; state when a fact needs live verification. "
        "Be clear about assumptions and ask a focused question if essential details "
        "are missing.\n\n"
        f"Original request:\n{original_request}\n\n"
        f"Confirmed intent:\n{confirmed_intent}"
    )
    result = engine.generate_final_answer(prompt)
    if result.get("ok") != "true":
        return "", result.get("error", "Answer generation failed."), ""
    answer = result.get("answer", "")
    if not isinstance(answer, str) or not answer.strip():
        return "", "The model returned an empty answer.", ""
    return answer.strip(), "", "AI-generated; not live-verified"


def build_image_search_subject(original_request: str, confirmed_intent: str) -> str:
    text = re.sub(
        r"(?is)(?:additional details supplied by the user|user clarification|"
        r"confirmed clarification):.*$",
        "",
        confirmed_intent,
    )
    text = re.sub(
        r"(?i)^\s*(?:the user is asking|the user wants information)\s+"
        r"(?:about|for)\s+",
        "",
        text,
    )
    if not text.strip():
        text = original_request
    ignored = {
        "a", "about", "an", "and", "are", "as", "at", "by", "can", "for", "from",
        "explain", "how", "i", "in", "is", "it", "me", "of", "on", "or", "please",
        "show", "summarize", "summarise", "tell", "that", "the", "this", "to",
        "user", "what", "with", "would",
    }
    terms = []
    for term in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", text):
        if term.lower() not in ignored and term.lower() not in {item.lower() for item in terms}:
            terms.append(term)
        if len(terms) == 5:
            break
    return " ".join(terms)


def record_proposal_decision(
    proposal: dict[str, Any],
    decision: str,
    edited_action: str | None = None,
) -> None:
    if decision == "edit":
        action = (edited_action or "").strip()
        if not action:
            raise ValueError("The proposed action cannot be empty.")
        proposal["proposed_action"] = action
        history_label = "Edited proposed action"
    elif decision == "approve":
        proposal["status"] = "Approved for demo · no action executed"
        history_label = "Approved for demo only"
    elif decision == "decline":
        proposal["status"] = "Declined · no action executed"
        history_label = "Declined"
    else:
        raise ValueError(f"Unsupported proposal decision: {decision}")

    history = st.session_state.mentor_action_history
    history.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "proposal_id": proposal["proposal_id"],
            "decision": history_label,
            "proposed_action": proposal["proposed_action"],
        }
    )
    st.session_state.mentor_action_history = history[-50:]
    st.session_state.mentor_proposal = proposal
    archive_current_chat(st.session_state, CHAT_HISTORY_PATH)


def get_action_type(text: str) -> str | None:
    text = text.lower()
    inventory_actions = (
        (r"\b(cancel|cancellation)\b", "cancel"),
        (r"\b(register|registration|enroll)\b", "register"),
        (r"\b(allocate|allocation|reserve|reservation)\b", "allocate"),
        (r"\b(collect|collection|pick up)\b", "collect"),
        (r"\b(recover|recovery|release)\b", "release"),
        (r"\b(receive|receipt|incoming supply)\b", "supply"),
        (r"\b(reconcile|reconciliation|physical count|adjustment)\b", "reconcile"),
        (r"\b(commit|commitment)\b", "commitment"),
        (r"\b(approve|approval)\b", "approve"),
        (r"\b(reject|decline)\b", "reject"),
    )
    for pattern, action in inventory_actions:
        if re.search(pattern, text):
            return action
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
    interpretation: Interpretation,
    clarification: str,
) -> bool:
    source = " ".join(
        (interpretation.label, interpretation.description, interpretation.rewritten_prompt)
    )
    source_action = get_action_type(source)
    clarification_action = get_action_type(clarification)
    return bool(
        source_action
        and clarification_action
        and source_action != clarification_action
    )


def compose_confirmed_intent(
    original_prompt: str,
    clarification: str,
    selected: Interpretation | None = None,
) -> str:
    if selected:
        return (
            f"{selected.rewritten_prompt}\n\n"
            f"Additional details supplied by the user: {clarification.strip()}"
        )
    return f"{original_prompt}\n\nUser clarification: {clarification.strip()}"


def render_inventory_records(
    rows: list[dict[str, Any]],
    columns: tuple[tuple[str, str], ...],
) -> None:
    if not rows:
        st.caption("No records to display.")
        return
    header = "".join(f"<th>{html.escape(label)}</th>" for label, _ in columns)
    body = []
    for row in rows:
        cells = []
        for label, key in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                value = f"{value:.1f}"
            text = html.escape(str(value if value is not None else "—"))
            if key == "status" or key.endswith("_status"):
                status_text = text.lower()
                css_class = (
                    "healthy"
                    if status_text in {
                        "healthy", "allocated", "collected", "active", "approved"
                    }
                    else "shortage"
                    if status_text in {
                        "expired", "cancelled", "high", "shortage risk", "inactive", "stale"
                    }
                    else "reorder"
                )
                cells.append(
                    f'<td><span class="inventory-status {css_class}">{text}</span></td>'
                )
            else:
                cells.append(f"<td>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown(
        '<div class="inventory-table-wrap"><table class="inventory-table">'
        f"<thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )


def inventory_risk(operation: str, payload: dict[str, Any]) -> tuple[str, str]:
    if operation in {
        "approve_proposal",
        "recovery_proposal",
        "cancel_registration",
        "daily_close",
        "add_commitment",
        "release_commitment",
    }:
        return "high", "This action can change active stock commitments or the verified inventory balance."
    if operation in {
        "allocation_proposal",
        "collect_reservation",
        "receive_supply",
        "confirm_supply",
        "configure_window",
    }:
        return "medium", "This action affects an inventory workflow and requires explicit review."
    if operation == "register":
        return "low", "Registration records demand but does not reserve or remove physical stock."
    if operation == "modify_registration":
        return "medium", "Changing a registration can affect future allocation and waiting-list order."
    return "medium", "Review the displayed values before confirming this inventory operation."


def commitment_missing_information(payload: dict[str, Any]) -> list[str]:
    destination_type = str(payload.get("destination_type") or "").strip()
    destination_reference = str(payload.get("destination_reference") or "").strip()
    if not destination_type or not destination_reference:
        return ["Commitment destination is not specified."]
    return []


def format_clarity_items(items: list[str]) -> str:
    return "\n".join(f"- {html.escape(str(item))}" for item in items)


def commitment_clarification_question(
    store: InventoryStore,
    payload: dict[str, Any],
) -> str:
    product_id = str(payload.get("product_id", ""))
    product = next(
        (
            item
            for item in store.list_products()
            if item["product_id"] == product_id
        ),
        None,
    )
    product_name = product["name"] if product else product_id or "this product"
    return f"Who or what should receive this {product_name} commitment?"


def sanitize_commitment_ambiguity(result: dict[str, Any]) -> dict[str, Any]:
    sanitized = dict(result)
    generic_terms = {"commit", "commitment", "available", "synthetic", "unit", "units"}
    words = result.get("confusing_words", [])
    relevant_words = [
        str(word)
        for word in words
        if str(word).strip(" .,!?:;").lower() not in generic_terms
    ]
    sanitized["confusing_words"] = relevant_words
    if words and not relevant_words:
        sanitized["is_ambiguous"] = False
        sanitized["interpretations"] = []
        sanitized["literal_meaning"] = (
            "The structured commitment fields provide a specific inventory intent."
        )
    return sanitized


def commitment_intent_summary(
    store: InventoryStore,
    pending: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    product_id = str(payload.get("product_id", ""))
    products = {item["product_id"]: item for item in store.list_products()}
    product = products.get(product_id)
    destination_type = str(payload.get("destination_type", "")).strip()
    destination_reference = str(payload.get("destination_reference", "")).strip()
    missing = commitment_missing_information(payload)
    validation_error = ""
    distribution_date = "Not applicable"
    if missing:
        destination = "Not provided"
        status = "Awaiting destination clarification"
    else:
        try:
            details = store.validate_other_commitment_destination(
                product_id,
                destination_type,
                destination_reference,
            )
            destination = details["destination_label"]
            if details.get("distribution_date"):
                distribution_date = details["distribution_date"]
            status = "Awaiting human approval"
        except InventoryStoreError as exc:
            destination = f"{destination_type.title()} · {destination_reference}"
            distribution_date = "Not provided"
            validation_error = str(exc)
            status = "Awaiting a valid destination"
    summary = {
        "Product name": product["name"] if product else "Not found",
        "Product ID": product_id or "Not provided",
        "Quantity": payload.get("quantity", "Not provided"),
        "Destination": destination,
        "Distribution date": distribution_date,
        "Description": str(payload.get("description") or "").strip() or "Not provided",
        "Risk level": pending.get("risk_level", "medium").upper(),
        "Current commitment status": status,
    }
    if validation_error:
        summary["Destination validation"] = validation_error
    return summary


def render_commitment_stock_impact(
    store: InventoryStore,
    payload: dict[str, Any],
) -> bool:
    st.markdown("**Stock impact before approval**")
    try:
        metrics = store.inventory_metrics(str(payload.get("product_id", "")))
    except InventoryStoreError as exc:
        st.error(f"Inventory validation failed: {exc}")
        return False
    except sqlite3.Error as exc:
        st.error(f"Inventory database check failed: {exc}")
        return False

    quantity = payload.get("quantity")
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity <= 0:
        st.error("Committed quantity must be a positive whole number.")
        return False
    available = int(metrics["available_stock"])
    projected = available - quantity
    columns = st.columns(3)
    columns[0].metric("Net available now", available)
    columns[1].metric("Requested commitment", quantity)
    columns[2].metric("Available if approved", projected)
    if projected < 0:
        st.error("Requested quantity exceeds actual net available stock.")
        return False
    st.caption("Availability is calculated from the stock ledger and active reservations.")
    return True


def queue_inventory_action(
    engine: AmbiguityFirewallEngine,
    connected: bool,
    operation: str,
    instruction: str,
    payload: dict[str, Any],
) -> None:
    missing_information = (
        commitment_missing_information(payload)
        if operation == "add_commitment"
        else []
    )
    if missing_information:
        result_data = {
            "is_ambiguous": True,
            "confusing_words": [],
            "interpretations": [],
            "literal_meaning": missing_information[0],
        }
    else:
        if not ensure_model_available(connected):
            return
        with st.spinner("PS-6 is checking this inventory instruction..."):
            result = engine.detect_ambiguity(
                instruction.strip(),
                user_id="mentor_inventory_manager",
            )
        if result.error:
            render_notice(
                f"PS-6 could not verify the instruction. Nothing was changed. {result.error}",
                "error",
            )
            return
        result_data = result.to_dict()
        if operation == "add_commitment":
            result_data = sanitize_commitment_ambiguity(result_data)
    risk_level, risk_reason = inventory_risk(operation, payload)
    st.session_state.inventory_pending = {
        "id": uuid.uuid4().hex[:10],
        "operation": operation,
        "instruction": instruction.strip(),
        "payload": payload,
        "result": result_data,
        "risk_level": risk_level,
        "risk_reason": risk_reason,
        "missing_information": missing_information,
        "clarified": False,
    }
    st.rerun()


def finish_inventory_action(message: str, kind: str = "success") -> None:
    st.session_state.inventory_pending = None
    st.session_state.inventory_flash = (message, kind)
    st.rerun()


def execute_inventory_action(
    store: InventoryStore,
    pending: dict[str, Any],
    resolved_intent: str,
) -> None:
    operation = pending["operation"]
    if operation == "add_commitment" and pending.get("human_approved") is not True:
        render_notice(
            "Explicit human approval is required. No stock movement was committed.",
            "error",
        )
        return
    payload = dict(pending["payload"])
    if "instruction" in payload:
        payload["instruction"] = (
            f"{payload['instruction']}\n\nPS-6 confirmed intent: {resolved_intent}"
        )
    if "request" in payload:
        payload["request"] = (
            f"{payload['request']}\n\nPS-6 confirmed intent: {resolved_intent}"
        )
    try:
        if operation == "configure_window":
            store.configure_window(**payload)
            finish_inventory_action("Delivery window and allocation policy saved.")
        elif operation == "register":
            row, created = store.create_registration(**payload)
            st.session_state.inventory_registration_token = uuid.uuid4().hex
            if created:
                finish_inventory_action(
                    f"Demand registered as {row['registration_id']}. "
                    "It is not allocated until a manager-approved allocation."
                )
            else:
                finish_inventory_action(
                    f"Duplicate submission prevented. Existing registration: {row['registration_id']}.",
                    "warning",
                )
        elif operation == "modify_registration":
            store.modify_registration(**payload)
            finish_inventory_action("Registration updated before its configured deadline.")
        elif operation == "cancel_registration":
            has_allocations = payload.pop("has_allocations")
            if has_allocations:
                proposal = store.create_cancellation_proposal(**payload)
                finish_inventory_action(
                    f"Cancellation proposal {proposal['proposal_id']} is awaiting manager approval.",
                    "warning",
                )
            else:
                store.cancel_registration(
                    payload["registration_id"],
                    payload.get("today"),
                )
                finish_inventory_action("Eligible registration cancelled.")
        elif operation == "allocation_proposal":
            proposal = store.create_allocation_proposal(**payload)
            finish_inventory_action(
                f"Allocation proposal {proposal['proposal_id']} is ready for manager review."
            )
        elif operation == "approve_proposal":
            proposals = {
                item["proposal_id"]: item
                for item in store.list_proposals("pending")
            }
            proposal = proposals.get(payload["proposal_id"])
            if not proposal:
                raise InventoryStoreError("Proposal is no longer pending.")
            if proposal["operation_type"] == "allocation":
                result = store.approve_allocation(proposal["proposal_id"])
                finish_inventory_action(
                    f"Allocation approved. {len(result)} reservation(s) committed."
                )
            elif proposal["operation_type"] == "recovery":
                released = store.approve_recovery(
                    proposal["proposal_id"],
                    payload["as_of_date"],
                )
                finish_inventory_action(
                    f"Recovery approved. {released} units were released to available stock."
                )
            elif proposal["operation_type"] == "cancellation":
                released = store.approve_cancellation(proposal["proposal_id"])
                finish_inventory_action(
                    f"Cancellation approved. {released} uncollected units were released."
                )
            elif proposal["operation_type"] == "daily_close":
                store.approve_daily_close(proposal["proposal_id"])
                finish_inventory_action(
                    "Daily physical-count adjustment approved and recorded in the ledger."
                )
            else:
                raise InventoryStoreError("Unsupported proposal type.")
        elif operation == "reject_proposal":
            store.reject_proposal(payload["proposal_id"], payload["reason"])
            finish_inventory_action("Proposal rejected. No inventory movement was committed.", "warning")
        elif operation == "collect_reservation":
            store.collect_reservation(**payload)
            finish_inventory_action(
                "Simulated collection recorded. Physical and reserved balances were updated."
            )
        elif operation == "recovery_proposal":
            proposal = store.create_recovery_proposal(**payload)
            finish_inventory_action(
                f"Recovery proposal {proposal['proposal_id']} is awaiting manager approval.",
                "warning",
            )
        elif operation == "add_supply":
            supply_id = store.add_incoming_supply(**payload)
            finish_inventory_action(
                f"Incoming supply {supply_id} recorded. It is not available until physically received."
            )
        elif operation == "confirm_supply":
            store.confirm_incoming_supply(payload["supply_id"])
            finish_inventory_action("Incoming supply marked confirmed; it is still not available stock.")
        elif operation == "receive_supply":
            store.receive_supply(**payload)
            finish_inventory_action("Verified receipt added to physical stock exactly once.")
        elif operation == "add_commitment":
            commitment_id = store.add_other_commitment(**payload)
            if commitment_id == "duplicate":
                finish_inventory_action(
                    "Duplicate commitment prevented; no additional stock was reserved.",
                    "warning",
                )
            else:
                finish_inventory_action(
                    f"Other stock commitment recorded as {commitment_id}."
                )
        elif operation == "release_commitment":
            store.release_other_commitment(**payload)
            finish_inventory_action("Other stock commitment released.")
        elif operation == "daily_close":
            result = store.close_day(**payload)
            if result.get("status") == "pending":
                finish_inventory_action(
                    f"Physical-count discrepancy proposal {result['proposal_id']} is awaiting manager approval.",
                    "warning",
                )
            else:
                finish_inventory_action("Daily close reconciled and next-day opening recorded.")
        elif operation == "set_customer_status":
            store.set_customer_status(**payload)
            finish_inventory_action("Customer status updated for future recovery reviews.")
        else:
            raise InventoryStoreError("Unsupported inventory operation.")
    except StaleProposalError as exc:
        if operation == "approve_proposal":
            store.mark_proposal_stale(payload["proposal_id"], str(exc))
            finish_inventory_action(
                f"{exc} The proposal was marked stale; no inventory movement was committed.",
                "warning",
            )
            return
        render_notice(f"{exc} No stock movement was committed.", "error")
    except InventoryStoreError as exc:
        render_notice(f"{exc} No stock movement was committed.", "error")
    except sqlite3.Error as exc:
        render_notice(
            f"Inventory database operation failed; the transaction was rolled back. {exc}",
            "error",
        )


def render_inventory_intent_review(
    store: InventoryStore,
) -> None:
    pending = st.session_state.inventory_pending
    if not pending:
        return
    result = pending["result"]
    is_commitment = pending["operation"] == "add_commitment"
    payload = pending["payload"]
    effective_payload = dict(payload)
    if is_commitment:
        destination_type_key = f"commitment_destination_type_{pending['id']}"
        destination_reference_key = f"commitment_destination_reference_{pending['id']}"
        effective_payload["destination_type"] = st.session_state.get(
            destination_type_key,
            payload.get("destination_type", ""),
        )
        effective_payload["destination_reference"] = st.session_state.get(
            destination_reference_key,
            payload.get("destination_reference", ""),
        )
    operation_label = pending["operation"].replace("_", " ").title()
    st.markdown("### PS-6 intent checkpoint")
    with st.container(border=True):
        st.markdown(f"**Inventory operation:** {html.escape(operation_label)}")
        st.markdown("**Original instruction**")
        st.markdown(
            f'<div class="request-preview">{html.escape(pending["instruction"])}</div>',
            unsafe_allow_html=True,
        )
        confusing_words = result.get("confusing_words", [])
        missing_information = (
            commitment_missing_information(effective_payload)
            if is_commitment
            else pending.get("missing_information", [])
        )
        if is_commitment and missing_information:
            st.markdown("**Missing information**")
            st.markdown(format_clarity_items(missing_information))
            st.warning(commitment_clarification_question(store, payload))
        elif result.get("is_ambiguous") and not pending.get("clarified"):
            st.markdown("**Ambiguous words or missing information**")
            if confusing_words:
                st.markdown(
                    format_clarity_items([str(word) for word in confusing_words])
                )
            else:
                st.write(result.get("literal_meaning", "The model found multiple possible meanings."))
        elif is_commitment and pending.get("clarified"):
            st.success("Intent clarified. Review the validated destination and stock impact below.")
        else:
            st.success("PS-6 found no ambiguity in this instruction.")
        risk = pending["risk_level"]
        st.markdown(
            f'<span class="risk-pill risk-{risk}">RISK · {risk.upper()}</span>'
            f'<span class="muted-copy"> {html.escape(pending["risk_reason"])}</span>',
            unsafe_allow_html=True,
        )
        st.markdown("**Intent summary to verify**")
        if is_commitment:
            summary = commitment_intent_summary(store, pending, effective_payload)
            st.json(summary)
            if summary.get("Destination validation"):
                st.error(summary["Destination validation"])
            stock_can_commit = render_commitment_stock_impact(store, payload)
        else:
            st.json(payload)
            stock_can_commit = True

        interpretations = [
            Interpretation(**item)
            for item in result.get("interpretations", [])
        ]
        interp_by_id = {item.id: item for item in interpretations}

        needs_destination = is_commitment and bool(
            commitment_missing_information(payload)
        )
        needs_clarification = (
            result.get("is_ambiguous")
            and not pending.get("clarified")
            and not needs_destination
        )
        if needs_destination:
            with st.form(f"inventory_destination_{pending['id']}"):
                destination_type = st.selectbox(
                    "Destination type",
                    options=("", "customer", "order", "reservation"),
                    format_func=lambda value: {
                        "": "Choose a destination",
                        "customer": "Customer",
                        "order": "Order / registration",
                        "reservation": "Reservation",
                    }[value],
                    key=destination_type_key,
                )
                destination_reference = st.text_input(
                    "Customer, order, or reservation reference",
                    key=destination_reference_key,
                    placeholder="For example, C-100 or an existing registration/reservation ID",
                )
                st.caption(
                    "Order references use existing registration IDs; this inventory schema "
                    "does not define a separate orders table."
                )
                continue_review = st.form_submit_button(
                    "Confirm destination and review commitment",
                    type="primary",
                )
                decline = st.form_submit_button("Decline commitment")
            if decline:
                st.session_state.inventory_pending = None
                st.session_state.inventory_flash = (
                    "Commitment declined. Inventory was not changed.",
                    "warning",
                )
                st.rerun()
                return
            if not continue_review:
                return
            payload["destination_type"] = destination_type
            payload["destination_reference"] = destination_reference.strip()
            missing = commitment_missing_information(payload)
            if missing:
                render_notice(missing[0], "error")
                return
            try:
                store.validate_other_commitment_destination(
                    payload["product_id"],
                    payload["destination_type"],
                    payload["destination_reference"],
                )
            except InventoryStoreError as exc:
                render_notice(str(exc), "error")
                return
            pending["payload"] = payload
            pending["missing_information"] = []
            pending["clarified"] = True
            pending["resolved_intent"] = (
                f"{pending['instruction']}\n\nConfirmed destination: "
                f"{payload['destination_type']} reference "
                f"{payload['destination_reference']}."
            )
            st.session_state.inventory_pending = pending
            st.rerun()
            return

        if needs_clarification:
            with st.form(f"inventory_intent_{pending['id']}"):
                if interpretations:
                    mode = st.radio(
                        "How will you resolve the ambiguity?",
                        ("Choose an interpretation", "Clarify manually"),
                        horizontal=True,
                        key=f"inventory_mode_{pending['id']}",
                    )
                else:
                    mode = "Clarify manually"
                    st.caption(
                        "No interpretations were returned; continue only with a manual clarification."
                    )
                selected_id = None
                if mode == "Choose an interpretation" and interpretations:
                    selected_id = st.radio(
                        "Possible interpretations",
                        options=[item.id for item in interpretations],
                        format_func=lambda item_id: (
                            f"{interp_by_id[item_id].label} — {interp_by_id[item_id].description}"
                        ),
                        index=None,
                        key=f"inventory_interpretation_{pending['id']}",
                    )
                    clarification = st.text_area(
                        "Minimum clarification",
                        key=f"inventory_clarification_{pending['id']}",
                        placeholder=(
                            "Add only the missing exact quantity, date, priority, allocation, "
                            "or release details."
                        ),
                    )
                else:
                    clarification = st.text_area(
                        "Your clarified instruction",
                        key=f"inventory_manual_{pending['id']}",
                        placeholder="State the exact intended action and any missing constraints.",
                    )
                st.caption(
                    "Minimum clarification: choose the intended meaning and add only details "
                    "that are still missing."
                )
                submitted = st.form_submit_button(
                    "Confirm clarification and continue",
                    type="primary",
                )
                decline = (
                    st.form_submit_button("Decline commitment")
                    if is_commitment
                    else False
                )
            if decline:
                st.session_state.inventory_pending = None
                st.session_state.inventory_flash = (
                    "Commitment declined. Inventory was not changed.",
                    "warning",
                )
                st.rerun()
                return
            if not submitted:
                return
            clarification = clarification.strip()
            if not clarification:
                render_notice(
                    "A clarification is required before this operation can proceed.",
                    "error",
                )
                return
            if mode == "Choose an interpretation" and selected_id:
                selected = interp_by_id.get(selected_id)
                if not selected:
                    render_notice("Selected interpretation is unavailable.", "error")
                    return
                if check_interpretation_conflict(selected, clarification):
                    render_notice(
                        "Clarification conflicts with the selected interpretation. Revise it before continuing.",
                        "error",
                    )
                    return
                resolved = (
                    f"{selected.rewritten_prompt}\n\n"
                    f"Manager clarification: {clarification}"
                )
            elif mode == "Clarify manually" or not interpretations:
                resolved = (
                    f"{pending['instruction']}\n\nConfirmed clarification: {clarification}"
                )
            else:
                render_notice(
                    "Select an interpretation before continuing.",
                    "error",
                )
                return
            if is_commitment:
                pending["clarified"] = True
                pending["resolved_intent"] = resolved
                pending["missing_information"] = []
                st.session_state.inventory_pending = pending
                st.rerun()
                return
            execute_inventory_action(store, pending, resolved)
            return

        if is_commitment:
            with st.form(f"inventory_commitment_approval_{pending['id']}"):
                clarification = st.text_area(
                    "Optional clarification",
                    key=f"inventory_commitment_note_{pending['id']}",
                    placeholder="Optional context; this field is not required.",
                )
                acknowledged = st.checkbox(
                    "I reviewed the destination, risk, and stock impact and approve this commitment.",
                    key=f"inventory_commitment_ack_{pending['id']}",
                )
                approved = st.form_submit_button(
                    "Approve and record commitment",
                    type="primary",
                )
                decline = st.form_submit_button("Decline commitment")
            if decline:
                st.session_state.inventory_pending = None
                st.session_state.inventory_flash = (
                    "Commitment declined. Inventory was not changed.",
                    "warning",
                )
                st.rerun()
                return
            if not approved:
                return
            if not acknowledged:
                render_notice(
                    "Review and explicitly approve the commitment before proceeding.",
                    "error",
                )
                return
            if not stock_can_commit:
                render_notice(
                    "The commitment exceeds available stock or failed inventory validation. "
                    "No stock movement was committed.",
                    "error",
                )
                return
            try:
                store.validate_other_commitment_destination(
                    payload["product_id"],
                    payload["destination_type"],
                    payload["destination_reference"],
                )
            except InventoryStoreError as exc:
                render_notice(f"{exc} No stock movement was committed.", "error")
                return
            pending["human_approved"] = True
            pending["payload"] = payload
            resolved = pending.get("resolved_intent", pending["instruction"])
            if clarification.strip():
                resolved = f"{resolved}\n\nOptional context: {clarification.strip()}"
            execute_inventory_action(store, pending, resolved)
            return

        with st.form(f"inventory_intent_{pending['id']}"):
            clarification = st.text_area(
                "Optional clarification",
                key=f"inventory_clear_details_{pending['id']}",
                placeholder="Add a constraint if the displayed intent summary needs correction.",
            )
            acknowledged = st.checkbox(
                "I verified the displayed details and authorize this operation.",
                key=f"inventory_ack_{pending['id']}",
            )
            submitted = st.form_submit_button(
                "Confirm intent and continue",
                type="primary",
            )
        if not submitted:
            return
        if not acknowledged:
            render_notice(
                "Verify the displayed details and authorize this operation before proceeding.",
                "error",
            )
            return
        resolved = (
            f"{pending['instruction']}\n\nAdditional details: {clarification.strip()}"
            if clarification.strip()
            else pending["instruction"]
        )
        execute_inventory_action(store, pending, resolved)


def render_sidebar(
    engine: AmbiguityFirewallEngine,
    connected: bool,
    model_names: list[str],
    database_connected: bool,
) -> str:
    model_name = display_model_name(getattr(engine.llm, "model", ""))
    navigation = {
        "Dashboard": "⌂",
        "Knowledge Intelligence": "▤",
        "Smart Inventory": "▦",
        "Human-Agent Interaction": "◉",
        "Clarity Center": "◇",
        "Activity / Audit": "≡",
        "Settings & Configuration": "⚙",
        "About zeroVague": "ⓘ",
    }
    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup"><div class="brand-mark">◈</div>'
            '<div><div class="brand-name">zeroVague</div>'
            '<div class="brand-caption">INTELLIGENCE PLATFORM</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="side-label">NAVIGATION</div>',
            unsafe_allow_html=True,
        )
        st.radio(
            "Application navigation",
            options=tuple(navigation),
            format_func=lambda page: f"{navigation[page]}   {page}",
            key="active_workspace",
            label_visibility="collapsed",
        )
        st.markdown(
            '<div class="demo-mode-badge"><span class="status-dot online"></span>'
            'SYNTHETIC DEMO MODE</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sidebar-model"><div class="model-status">'
            f'<span class="status-dot {"online" if connected else "offline"}"></span>'
            f'<span>{"OLLAMA CONNECTED" if connected else "OLLAMA OFFLINE"}</span></div>'
            f'<div class="model-name">{html.escape(model_name)}</div>'
            '<div class="model-foot">Local model · environment-configured</div></div>',
            unsafe_allow_html=True,
        )
        if connected and model_names:
            st.caption(
                "Available models: "
                + ", ".join(html.escape(name) for name in model_names)
            )
        st.markdown(
            '<div class="sidebar-model database-status"><div class="model-status">'
            f'<span class="status-dot {"online" if database_connected else "offline"}"></span>'
            '<span>INVENTORY DATABASE</span></div>'
            f'<div class="model-name">{"Connected" if database_connected else "Unavailable"}</div>'
            '<div class="model-foot">Local SQLite · synthetic records</div></div>',
            unsafe_allow_html=True,
        )
        st.caption("Private configuration is never displayed.")
    return st.session_state.active_workspace


def _set_active_workspace(page: str) -> None:
    st.session_state.active_workspace = page


def _local_illustration_data_uri() -> str:
    illustration_path = Path(__file__).with_name("assets") / "intent-firewall.svg"
    encoded = base64.b64encode(illustration_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def render_topbar(
    page: str,
    connected: bool,
    database_connected: bool,
) -> None:
    st.markdown(
        '<div class="app-topbar"><div><div class="eyebrow">ZERO VAGUE / WORKSPACE</div>'
        f'<div class="topbar-title">{html.escape(page)}</div></div>'
        '<div class="topbar-status">'
        f'<span class="status-chip {"status-online" if connected else "status-offline"}">'
        f'<span class="status-dot {"online" if connected else "offline"}"></span>'
        f'OLLAMA {"ONLINE" if connected else "OFFLINE"}</span>'
        f'<span class="status-chip {"status-online" if database_connected else "status-offline"}">'
        f'<span class="status-dot {"online" if database_connected else "offline"}"></span>'
        f'DATABASE {"CONNECTED" if database_connected else "UNAVAILABLE"}</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_dashboard(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore | None,
    connected: bool,
    model_names: list[str],
    database_error: str = "",
) -> None:
    model_name = display_model_name(getattr(engine.llm, "model", ""))
    hero_copy, hero_image = st.columns([1.5, 1])
    with hero_copy:
        st.markdown(
            '<div class="eyebrow">ONE INTELLIGENCE LAYER · THREE PRACTICAL WORKSPACES</div>'
            '<h1 class="dashboard-title">Understand intent.<br>Make better decisions.</h1>'
            '<p class="dashboard-copy">An AI-powered clarity and intelligence platform '
            'connecting knowledge analysis, inventory operations, and human-agent '
            'collaboration through one shared ambiguity-resolution layer.</p>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Human-Agent Interaction",
            type="primary",
            key="dashboard_open_agent",
            on_click=_set_active_workspace,
            args=("Human-Agent Interaction",),
        )
    with hero_image:
        st.markdown(
            f'<img class="dashboard-illustration" src="{_local_illustration_data_uri()}" '
            'alt="Local zeroVague intent firewall illustration">',
            unsafe_allow_html=True,
        )

    st.markdown("#### Live application status")
    status_columns = st.columns(3)
    with status_columns[0]:
        render_status_card(
            "Ollama",
            "Connected" if connected else "Offline",
            "Actual local endpoint check",
            "success" if connected else "warning",
        )
    with status_columns[1]:
        render_status_card(
            "Active model",
            model_name,
            "Environment-configured; secrets hidden",
            "info",
        )
    with status_columns[2]:
        render_status_card(
            "Inventory database",
            "Connected" if store else "Unavailable",
            "Local synthetic SQLite ledger",
            "success" if store else "error",
        )
    if database_error:
        render_notice(
            f"Inventory database could not be opened: {database_error}",
            "error",
        )
    elif connected and model_names:
        st.caption("Models reported by Ollama: " + ", ".join(model_names))

    if store:
        rows = store.list_inventory()
        totals = (
            ("Tracked products", len(rows), "Active synthetic catalog"),
            ("On-hand units", sum(row["physical_stock"] for row in rows), "Verified ledger balance"),
            ("Net available", sum(row["available_stock"] for row in rows), "After active commitments"),
            ("Shortage units", sum(row["shortage_quantity"] for row in rows), "Against unallocated demand"),
        )
        metric_columns = st.columns(4)
        for column, (label, value, caption) in zip(metric_columns, totals):
            with column:
                st.markdown(
                    '<div class="metric-card dashboard-metric"><div class="metric-label">'
                    f'{html.escape(label)}</div><div class="metric-value">{value}</div>'
                    f'<div class="metric-caption">{html.escape(caption)}</div></div>',
                    unsafe_allow_html=True,
                )
        st.caption(
            "Values come from the local inventory ledger. Confirmed incoming supply is "
            "shown separately and does not increase current availability until received."
        )

    st.markdown("#### Three practical workspaces")
    workspace_cards = (
        (
            "01",
            "Knowledge Intelligence",
            "Summarize source material, extract concepts, and map relationships.",
            "Knowledge Intelligence",
        ),
        (
            "02",
            "Smart Inventory",
            "Review synthetic stock, demand, shortages, reservations, and recovery.",
            "Smart Inventory",
        ),
        (
            "03",
            "Human-Agent Interaction",
            "Confirm intent, get an answer, and separately review proposed actions.",
            "Human-Agent Interaction",
        ),
    )
    workspace_columns = st.columns(3)
    for column, (number, title, description, page) in zip(
        workspace_columns,
        workspace_cards,
    ):
        with column:
            st.markdown(
                '<div class="workspace-card"><div class="workspace-card-number">'
                f'{number} / WORKSPACE</div><h3>{html.escape(title)}</h3>'
                f'<p>{html.escape(description)}</p></div>',
                unsafe_allow_html=True,
            )
            st.button(
                f"Open {title}",
                key=f"dashboard_open_{number}",
                use_container_width=True,
                disabled=page == "Smart Inventory" and store is None,
                on_click=_set_active_workspace,
                args=(page,),
            )

    st.markdown(
        '<div class="clarity-principle"><div class="eyebrow">THE ZERO VAGUE PRINCIPLE</div>'
        '<p>“AI understands possibilities. Humans provide intention.”</p>'
        '<span>PS-6 checks ambiguity, asks for clarification, and hands confirmed intent '
        'to the appropriate workspace. It does not execute external actions.</span></div>',
        unsafe_allow_html=True,
    )


def render_status_card(
    title: str,
    value: str,
    detail: str,
    status: str,
) -> None:
    st.markdown(
        f'<div class="status-card status-card-{status}"><div class="status-card-label">'
        f'{html.escape(title)}</div><div class="status-card-value">'
        f'{html.escape(value)}</div><div class="status-card-detail">'
        f'{html.escape(detail)}</div></div>',
        unsafe_allow_html=True,
    )


def render_clarity_center(store: InventoryStore | None) -> None:
    st.markdown('<div class="eyebrow">PS-6 / SHARED CLARITY LAYER</div>', unsafe_allow_html=True)
    st.markdown('<h2 class="workspace-title">Clarity Center</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="workspace-copy">A live view of the current request state. '
        'Nothing is shown as confirmed unless the session records that confirmation.</p>',
        unsafe_allow_html=True,
    )
    pending_agent = st.session_state.mentor_pending_intent
    pending_inventory = st.session_state.inventory_pending
    result = st.session_state.mentor_result
    proposal = st.session_state.mentor_proposal

    if pending_inventory:
        state = "Waiting for destination clarification" if (
            pending_inventory.get("missing_information")
            and not pending_inventory.get("clarified")
        ) else "Awaiting human approval" if pending_inventory["operation"] == "add_commitment" else (
            "Waiting for intent clarification"
            if pending_inventory["result"].get("is_ambiguous")
            and not pending_inventory.get("clarified")
            else "Intent clarified"
        )
        request = pending_inventory["instruction"]
        details = pending_inventory["result"]
        target_page = "Smart Inventory"
    elif pending_agent:
        state = "Waiting for clarification"
        request = pending_agent["prompt"]
        details = pending_agent["result"]
        target_page = "Human-Agent Interaction"
    elif proposal and proposal.get("status") == "Awaiting human approval":
        state = "Action awaiting approval"
        request = proposal["request"]
        details = {
            "literal_meaning": proposal["clarified_intent"],
            "confusing_words": [],
            "interpretations": [],
        }
        target_page = "Human-Agent Interaction"
    elif result:
        state = "Intent confirmed; answer ready"
        request = result["request"]
        details = {
            "literal_meaning": result["confirmed_intent"],
            "confusing_words": [],
            "interpretations": [],
        }
        target_page = "Human-Agent Interaction"
    else:
        state = "Ready for a request"
        request = ""
        details = {}
        target_page = ""

    status_kind = (
        "warning" if "Waiting" in state or "awaiting" in state.lower()
        else "success" if "confirmed" in state.lower() or "ready" in state.lower()
        else "info"
    )
    render_status_card(
        "CURRENT PS-6 STATUS",
        state,
        "Derived from this live session",
        status_kind,
    )
    stages = (
        ("01", "Original request"),
        ("02", "Ambiguity detection"),
        ("03", "Possible interpretations"),
        ("04", "Risk analysis"),
        ("05", "Clarification"),
        ("06", "Rewritten intent"),
        ("07", "User confirmation"),
        ("08", "Verified handoff"),
    )
    stage_columns = st.columns(4)
    for index, (number, label) in enumerate(stages):
        stage_columns[index % 4].markdown(
            '<div class="clarity-stage"><span>'
            f'{number}</span><b>{html.escape(label)}</b></div>',
            unsafe_allow_html=True,
        )

    if request:
        st.markdown("#### Current request")
        st.markdown(
            f'<div class="request-preview">{html.escape(request)}</div>',
            unsafe_allow_html=True,
        )
        if details.get("confusing_words"):
            st.markdown("**Ambiguous words or missing information**")
            st.markdown(format_clarity_items(details["confusing_words"]))
        if details.get("literal_meaning"):
            st.markdown("**Current interpretation / confirmed intent**")
            st.write(details["literal_meaning"])
        if pending_inventory and pending_inventory.get("operation") == "add_commitment":
            payload = pending_inventory.get("payload", {})
            product_id = payload.get("product_id", "Not provided")
            product_name = "Not available"
            if store:
                product = next(
                    (
                        item
                        for item in store.list_products()
                        if item["product_id"] == product_id
                    ),
                    None,
                )
                if product:
                    product_name = product["name"]
            destination_type = payload.get("destination_type") or "Destination"
            destination = (
                f"{destination_type}: {payload.get('destination_reference')}"
                if payload.get("destination_reference")
                else "Not provided"
            )
            st.markdown("#### Commitment review")
            summary_columns = st.columns(5)
            summary_values = (
                ("Product", product_name),
                ("Product ID", product_id),
                ("Quantity", payload.get("quantity", "Not provided")),
                ("Destination", destination),
                ("Status", state),
            )
            for column, (label, value) in zip(summary_columns, summary_values):
                with column:
                    render_status_card(label, str(value), "Current session record", "info")
            optional_fields = (
                (
                    "Distribution date",
                    payload.get("distribution_date") or "Not provided",
                ),
                (
                    "Description (optional)",
                    payload.get("description") or "Not provided",
                ),
            )
            for column, (label, value) in zip(st.columns(2), optional_fields):
                with column:
                    render_status_card(label, str(value), "Current session record", "info")
            risk_level = pending_inventory.get("risk_level")
            risk_reason = pending_inventory.get("risk_reason")
            risk_status = {
                "low": "success",
                "medium": "warning",
                "high": "error",
            }.get(str(risk_level or "").lower(), "info")
            render_status_card(
                "CURRENT RISK",
                str(risk_level).title() if risk_level else "Not assessed",
                str(risk_reason or "No risk detail was recorded."),
                risk_status,
            )
        elif proposal and proposal.get("risk_level"):
            risk_status = {
                "low": "success",
                "medium": "warning",
                "high": "error",
            }.get(str(proposal["risk_level"]).lower(), "info")
            render_status_card(
                "PROPOSED ACTION RISK",
                str(proposal["risk_level"]).title(),
                str(proposal.get("risk_reason") or "Review the proposed action before approval."),
                risk_status,
            )
        interpretations = details.get("interpretations", [])
        if interpretations:
            st.markdown("**Possible interpretations**")
            for interpretation in interpretations:
                st.markdown(
                    f"- **{html.escape(interpretation['label'])}:** "
                    f"{html.escape(interpretation['description'])}"
                )
        st.button(
            f"Review in {target_page}",
            type="primary",
            key="clarity_open_pending",
            on_click=_set_active_workspace,
            args=(target_page,),
        )
    else:
        st.info("No request is waiting for PS-6 clarification or human approval.")
        st.button(
            "Start in Human-Agent Interaction",
            type="primary",
            key="clarity_start_request",
            on_click=_set_active_workspace,
            args=("Human-Agent Interaction",),
        )

    st.caption(
        "This view reports session state only. It does not infer a completed execution "
        "or perform an action."
    )


def render_activity_workspace(store: InventoryStore | None) -> None:
    st.markdown('<div class="eyebrow">SESSION + INVENTORY EVENTS</div>', unsafe_allow_html=True)
    st.markdown('<h2 class="workspace-title">Activity & audit history</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="workspace-copy">Review available audit records. Inventory events are '
        'stored in SQLite; human-agent proposal decisions are limited to this session.</p>',
        unsafe_allow_html=True,
    )
    if store:
        st.markdown("#### Inventory audit log")
        audit = store.audit_history()
        if audit:
            render_data_table(audit)
        else:
            st.info("No inventory audit events are recorded yet.")
    else:
        st.warning("The inventory database is unavailable; its audit log cannot be read.")

    st.markdown("#### Human-agent review activity")
    history = st.session_state.mentor_action_history
    if history:
        render_data_table(history)
    else:
        st.info("No human-agent proposal decisions have been recorded in this session.")


def render_data_table(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    columns = list(records[0])
    headers = "".join(
        f"<th scope=\"col\">{html.escape(column.replace('_', ' ').title())}</th>"
        for column in columns
    )
    rows = []
    for record in records:
        cells = "".join(
            "<td>"
            + html.escape(str(record.get(column) if record.get(column) is not None else ""))
            + "</td>"
            for column in columns
        )
        rows.append(f"<tr>{cells}</tr>")
    st.markdown(
        '<div class="data-table-wrap"><table class="data-table"><thead><tr>'
        f"{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def render_about() -> None:
    st.markdown('<div class="eyebrow">PRODUCT OVERVIEW</div>', unsafe_allow_html=True)
    st.markdown('<h2 class="workspace-title">About zeroVague</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="workspace-copy">One intelligence layer. Three practical workspaces.</p>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown(
            '<div class="about-card"><div class="eyebrow">CORE PRINCIPLE</div>'
            '<h3>AI understands possibilities.<br>Humans provide intention.</h3>'
            '<p>PS-6 Clarity identifies uncertainty and keeps consequential decisions '
            'visible. The workspaces apply that shared approach to knowledge analysis, '
            'synthetic inventory operations, and human-agent collaboration.</p></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f'<img class="about-illustration" src="{_local_illustration_data_uri()}" '
            'alt="zeroVague intent firewall artwork">',
            unsafe_allow_html=True,
        )
    st.markdown("#### What this demonstration supports")
    st.markdown(
        "- **Knowledge:** source-grounded summaries, concept extraction, and relationships.\n"
        "- **Inventory:** synthetic SQLite stock, demand, allocation, incoming supply, "
        "recovery, and audit workflows.\n"
        "- **Human-agent:** confirmed answers or drafts, separate action proposals, "
        "risk display, and human review.\n"
        "- **Clarity:** ambiguity detection and user confirmation before a request proceeds."
    )
    st.caption(
        "This local demonstration does not contact suppliers, create purchase orders, "
        "or execute external actions."
    )


def render_settings_page(
    engine: AmbiguityFirewallEngine,
    connected: bool,
    model_names: list[str],
    store: InventoryStore | None,
) -> None:
    model_name = display_model_name(getattr(engine.llm, "model", ""))
    st.markdown('<div class="eyebrow">LOCAL RUNTIME · NO SECRETS DISPLAYED</div>', unsafe_allow_html=True)
    st.markdown('<h2 class="workspace-title">Settings & configuration</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="workspace-copy">Review the configuration currently used by this local '
        'demo. Change private values in your local environment file; they are never shown here.</p>',
        unsafe_allow_html=True,
    )
    columns = st.columns(3)
    settings = (
        (
            "Language model",
            model_name,
            "Resolved from the local application configuration.",
            "info",
        ),
        (
            "Ollama endpoint",
            "Connected" if connected else "Unavailable",
            "Connection status is checked against the configured local endpoint.",
            "success" if connected else "warning",
        ),
        (
            "Inventory storage",
            "Connected" if store else "Unavailable",
            "Synthetic inventory is stored in the local SQLite database.",
            "success" if store else "error",
        ),
    )
    for column, (title, value, detail, status) in zip(columns, settings):
        with column:
            render_status_card(title, value, detail, status)
    if connected and model_names:
        st.markdown("#### Models reported by Ollama")
        for model in model_names:
            st.markdown(
                f'<span class="concept-chip">{html.escape(model)}</span>',
                unsafe_allow_html=True,
            )
    st.info(
        "Model endpoints, credentials, and database paths are intentionally not displayed. "
        "No user preference or model switch is persisted by this demo."
    )


def parse_knowledge_sections(markdown: str) -> list[tuple[str, str]]:
    heading_matches = list(
        re.finditer(r"(?m)^\s{0,3}#{1,4}\s+(.+?)\s*#*\s*$", markdown)
    )
    if not heading_matches:
        content = markdown.strip()
        return [("Analysis", content)] if content else []
    sections = []
    for index, match in enumerate(heading_matches):
        start = match.end()
        end = (
            heading_matches[index + 1].start()
            if index + 1 < len(heading_matches)
            else len(markdown)
        )
        content = markdown[start:end].strip()
        if content:
            sections.append((match.group(1).strip(), content))
    return sections or [("Analysis", markdown.strip())]


def run_knowledge_analysis(
    engine: AmbiguityFirewallEngine,
    pending: dict[str, Any],
    confirmed_intent: str,
) -> KnowledgeDecisionPack | None:
    """Run application-level analysis after PS-6 has confirmed the intent."""

    with st.spinner("Building the evidence-checked Knowledge Decision Pack..."):
        try:
            pack = build_knowledge_decision_pack(
                engine,
                confirmed_intent,
                pending["documents"],
                pending["sections"],
            )
        except (KnowledgeGenerationError, KnowledgeSourceError) as exc:
            render_notice(str(exc), "error")
            return None
    pack.confirmed_intent = confirmed_intent
    st.session_state.knowledge_decision_pack = pack
    st.session_state.mentor_knowledge_result = (
        pack.executive_summary or pack.raw_answer
    )
    st.session_state.knowledge_pending_intent = None
    return pack


def queue_knowledge_analysis(
    engine: AmbiguityFirewallEngine,
    connected: bool,
    request: str,
    documents: list[SourceDocument],
    sections: list[str],
) -> None:
    """Send the PS-1 request through the original PS-6 checkpoint first."""

    st.session_state.knowledge_decision_pack = None
    st.session_state.knowledge_pending_intent = None
    st.session_state.mentor_knowledge_result = ""

    if not documents:
        render_notice("Add at least one source document before requesting an analysis.", "error")
        return
    if not sections:
        render_notice("Choose at least one analysis output.", "error")
        return
    if not request.strip():
        render_notice("Describe what the knowledge workspace should do.", "error")
        return
    if not ensure_model_available(connected):
        return

    with st.spinner("PS-6 is checking the knowledge request for ambiguity..."):
        result = engine.detect_ambiguity(
            request.strip(),
            user_id="mentor_knowledge_user",
        )
    if result.error:
        render_notice(
            f"PS-6 could not verify this request; no analysis was generated. {result.error}",
            "error",
        )
        return

    pending = {
        "id": uuid.uuid4().hex[:10],
        "request": request.strip(),
        "documents": documents,
        "sections": sections,
        "result": result.to_dict(),
    }
    if result.is_ambiguous:
        st.session_state.knowledge_pending_intent = pending
        return

    pending["clarified"] = True
    run_knowledge_analysis(engine, pending, request.strip())


def render_knowledge_intent_review(
    engine: AmbiguityFirewallEngine,
    connected: bool,
) -> None:
    pending = st.session_state.knowledge_pending_intent
    if not pending:
        return

    result = pending["result"]
    st.markdown(
        '<div class="ambiguity-banner"><span class="notice-icon">!</span>'
        '<div><b>PS-6 intent checkpoint</b>'
        '<p>The knowledge request is paused. No analysis has been generated yet.</p>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown("**Original request**")
        st.markdown(
            f'<div class="request-preview">{html.escape(pending["request"])}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Literal interpretation**")
        st.write(result.get("literal_meaning", "Not available."))
        confusing_words = result.get("confusing_words", [])
        if confusing_words:
            chips = "".join(
                f'<span class="concept-chip">{html.escape(str(word))}</span>'
                for word in confusing_words
            )
            st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)

        suggestion = result.get("suggested_preference")
        if suggestion:
            st.info(
                "Preference memory suggests "
                f"“{suggestion.get('label', 'a previous choice')}” "
                f"({suggestion.get('reason', 'past choices')}). "
                "This is only a hint; it never replaces your confirmation."
            )

        interpretations = [
            Interpretation(**item) for item in result.get("interpretations", [])
        ]
        interp_by_id = {item.id: item for item in interpretations}
        if interpretations:
            mode = st.radio(
                "How would you like to clarify?",
                ("Choose a possible meaning", "Explain it manually"),
                horizontal=True,
                key=f"knowledge_mode_{pending['id']}",
            )
        else:
            mode = "Explain it manually"
            st.caption("No interpretations were returned. A manual clarification is available.")

        if mode == "Choose a possible meaning" and interpretations:
            selected_id = st.radio(
                "Choose the intended meaning",
                options=[item.id for item in interpretations],
                format_func=lambda option_id: interp_by_id[option_id].label,
                index=None,
                key=f"knowledge_interpretation_{pending['id']}",
            )
            if selected_id:
                st.caption(interp_by_id[selected_id].description)
            clarification = st.text_area(
                "Add the missing details",
                key=f"knowledge_details_{pending['id']}",
                placeholder="Specify the audience, scope, or outcome you intended.",
            )
        else:
            selected_id = None
            clarification = st.text_area(
                "Your intended meaning",
                key=f"knowledge_manual_{pending['id']}",
                placeholder="Explain what you meant, including any important constraints.",
            )

        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            confirm = st.button(
                "Confirm intent and analyze",
                type="primary",
                width="stretch",
                key=f"knowledge_confirm_{pending['id']}",
            )
        with cancel_col:
            cancel = st.button(
                "Cancel request",
                width="stretch",
                key=f"knowledge_cancel_{pending['id']}",
            )

        if cancel:
            st.session_state.knowledge_pending_intent = None
            render_notice("Knowledge request cancelled. No analysis was generated.", "warning")
            st.rerun()

        if confirm:
            clarification = clarification.strip()
            if not clarification:
                render_notice("Provide the missing intent details before continuing.", "error")
                return

            selected = interp_by_id.get(selected_id) if selected_id else None
            if selected_id and selected is None:
                render_notice("That interpretation is no longer available.", "error")
                return
            if selected and check_interpretation_conflict(selected, clarification):
                render_notice(
                    "The clarification conflicts with the selected meaning. "
                    "Choose another meaning or revise the details.",
                    "error",
                )
                return
            if not ensure_model_available(connected):
                return

            confirmed_intent = compose_confirmed_intent(
                pending["request"],
                clarification,
                selected,
            )
            if run_knowledge_analysis(engine, pending, confirmed_intent) is not None:
                st.rerun()


def _render_pack_bullets(title: str, items: list[str]) -> None:
    if not items:
        return
    st.markdown(f"#### {title}")
    for item in items:
        st.markdown(f"- {item}")


def render_knowledge_pack(pack: KnowledgeDecisionPack) -> None:
    st.markdown(
        '<div class="result-label">KNOWLEDGE DECISION PACK · EVIDENCE CHECKED</div>',
        unsafe_allow_html=True,
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("Evidence coverage", f"{pack.evidence_coverage:.0%}")
    metric_columns[1].metric("Supported claims", pack.supported_claims)
    metric_columns[2].metric("Unsupported", pack.unsupported_claims)
    metric_columns[3].metric("Sources", len(pack.documents))

    if pack.generation_note:
        render_notice(pack.generation_note, "warning")

    with st.container(border=True):
        st.markdown("#### Decision")
        st.write(pack.decision or "Not provided.")
        if pack.confirmed_intent:
            st.caption(f"PS-6 confirmed intent: {pack.confirmed_intent}")

    st.markdown("#### Evidence audit")
    if pack.key_claims:
        rows = [
            {
                "Claim": claim.claim,
                "Source": claim.document,
                "Page": claim.page,
                "Status": claim.status,
                "Quote": claim.quote,
                "Check": claim.reason,
            }
            for claim in pack.key_claims
        ]
        render_data_table(rows)
    else:
        st.caption(
            "No citations were returned, so no claims were auto-verified. "
            "Treat the brief as unverified until a page-level check is added."
        )

    if "Executive summary" in pack.sections and pack.executive_summary:
        st.markdown("#### Executive summary")
        st.markdown(pack.executive_summary)

    if "Key concepts" in pack.sections and pack.key_concepts:
        st.markdown("#### Key concepts")
        for concept in pack.key_concepts:
            st.markdown(f"- **{concept['name']}**: {concept['explanation']}")

    if "Concept relationships" in pack.sections:
        _render_pack_bullets("Concept relationships", pack.concept_relationships)
    if "Important findings" in pack.sections:
        _render_pack_bullets("Important findings", pack.important_findings)
    if "Research questions" in pack.sections:
        _render_pack_bullets("Research questions", pack.research_questions)
    if "Plain-language explanation" in pack.sections and pack.plain_language:
        st.markdown("#### Plain-language explanation")
        st.markdown(pack.plain_language)
    if "Remaining uncertainties" in pack.sections:
        _render_pack_bullets("Remaining uncertainties", pack.remaining_uncertainties)

    _render_pack_bullets("Recommended actions", pack.recommended_actions)

    with st.expander("Source map"):
        for document in pack.documents:
            st.markdown(
                f"**{document.name}** · {document.page_count} page(s)"
            )
            st.caption(
                ", ".join(
                    f"page {page.page}: {len(page.text)} characters"
                    for page in document.pages
                )
            )

    download_col, markdown_col = st.columns(2)
    with download_col:
        st.download_button(
            "Download decision pack (JSON)",
            data=json.dumps(pack.to_dict(), indent=2),
            file_name="knowledge_decision_pack.json",
            mime="application/json",
            width="stretch",
        )
    with markdown_col:
        st.download_button(
            "Download decision pack (Markdown)",
            data=knowledge_pack_to_markdown(pack),
            file_name="knowledge_decision_pack.md",
            mime="text/markdown",
            width="stretch",
        )


def render_knowledge_workspace(
    engine: AmbiguityFirewallEngine,
    connected: bool,
) -> None:
    st.markdown('<div class="eyebrow">01 / KNOWLEDGE INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown('<h2 class="workspace-title">Turn complex information into clear understanding</h2>',
                unsafe_allow_html=True)
    st.markdown(
        '<p class="workspace-copy">Analyze supplied source material. Every finding stays '
        'grounded in the text you provide; missing evidence is called out rather than invented.</p>',
        unsafe_allow_html=True,
    )
    with st.expander("Load a synthetic sample source"):
        st.caption(
            "This short instructional example is synthetic and is not presented as research data."
        )
        if st.button("Load sample text", key="knowledge_load_sample"):
            st.session_state.knowledge_source = (
                "Synthetic example — reviewing an AI-generated summary\n\n"
                "A research team checks an AI-generated summary against its source document "
                "before sharing it. Reviewers verify that each key claim appears in the "
                "source, identify terms that could have multiple meanings, and note evidence "
                "that is missing. If the summary contains unsupported claims, the team "
                "revises the summary or marks the claim as unverified. The review process "
                "does not add facts that were not present in the source."
            )
            st.rerun()

    with st.form("knowledge_form"):
        knowledge_request = st.text_area(
            "What should the knowledge workspace do?",
            value="Analyze this source and produce a grounded knowledge brief.",
            height=90,
            help=(
                "PS-6 checks this instruction before any analysis runs. Ambiguous "
                "requests are paused until you confirm the intended meaning."
            ),
            key="knowledge_request",
        )
        uploaded_files = st.file_uploader(
            "Upload source text or PDF (optional, multiple allowed)",
            type=("txt", "md", "pdf"),
            accept_multiple_files=True,
            help=(
                "Text and Markdown are always supported. PDF page references use the "
                "optional pypdf package when it is installed."
            ),
        )
        source_text = st.text_area(
            "Source material",
            height=210,
            placeholder=(
                "Paste notes, a short article, product documentation, or other text "
                "you want to understand..."
            ),
            key="knowledge_source",
        )
        analysis_options = st.multiselect(
            "Analysis to generate",
            (
                "Executive summary",
                "Key concepts",
                "Concept relationships",
                "Important findings",
                "Research questions",
                "Plain-language explanation",
                "Remaining uncertainties",
            ),
            default=(
                "Executive summary",
                "Key concepts",
                "Concept relationships",
                "Important findings",
                "Research questions",
                "Remaining uncertainties",
            ),
            key="knowledge_analysis_options",
        )
        submitted = st.form_submit_button(
            "Analyze source material",
            type="primary",
            width="stretch",
        )

    if submitted:
        documents: list[SourceDocument] = []
        if uploaded_files:
            for uploaded_file in uploaded_files:
                raw_file = uploaded_file.getvalue()
                if len(raw_file) > 10 * 1024 * 1024:
                    render_notice(
                        f"Uploaded source {uploaded_file.name} exceeds the 10 MB limit.",
                        "error",
                    )
                    return
                try:
                    documents.append(parse_source_bytes(uploaded_file.name, raw_file))
                except KnowledgeSourceError as exc:
                    render_notice(str(exc), "error")
                    return
            if source_text.strip():
                st.info("Uploaded files are used; the pasted text is not included.")
        elif source_text.strip():
            documents.append(parse_source_document("Pasted source", source_text))

        if not documents:
            render_notice("Add source material before requesting an analysis.", "error")
        elif not analysis_options:
            render_notice("Choose at least one analysis output.", "error")
        elif not knowledge_request.strip():
            render_notice("Describe what the knowledge workspace should do.", "error")
        else:
            queue_knowledge_analysis(
                engine,
                connected,
                knowledge_request.strip(),
                documents,
                list(analysis_options),
            )

    if st.session_state.knowledge_pending_intent:
        render_knowledge_intent_review(engine, connected)
    if st.session_state.knowledge_decision_pack:
        render_knowledge_pack(st.session_state.knowledge_decision_pack)


def render_inventory_overview(store: InventoryStore) -> None:
    rows = store.list_inventory()
    total_demand = sum(row["registered_demand"] for row in rows)
    metrics = (
        ("Products", len(rows), "Active materials", "cyan"),
        ("On hand", sum(row["physical_stock"] for row in rows), "Verified ledger stock", "green"),
        ("Incoming", sum(row["confirmed_incoming"] for row in rows), "Confirmed; not yet available", "violet"),
        ("Allocated / committed", sum(row["reserved_stock"] for row in rows), "Active reserved units", "amber"),
        ("Net available", sum(row["available_stock"] for row in rows), "Current ledger availability", "cyan"),
        ("Order demand", total_demand, "Registered quantities", "violet"),
        ("Backlog", sum(row["unallocated_demand"] for row in rows), "Unallocated demand", "amber"),
        ("Shortage lines", sum(row["shortage_quantity"] > 0 for row in rows), "Products with a current shortage", "coral"),
    )
    for metric_row in range(2):
        columns = st.columns(4)
        for column, (label, value, caption, accent) in zip(
            columns,
            metrics[metric_row * 4 : (metric_row + 1) * 4],
        ):
            with column:
                st.markdown(
                    f'<div class="metric-card accent-{accent}"><div class="metric-label">'
                    f'{html.escape(label)}</div><div class="metric-value">{value}</div>'
                    f'<div class="metric-caption">{html.escape(caption)}</div></div>',
                    unsafe_allow_html=True,
                )
    st.caption(
        "Current net availability = verified on-hand stock − active reservations and "
        "other commitments. Confirmed incoming supply is displayed separately and "
        "does not count as available until physically received."
    )
    if rows:
        with st.container(border=True):
            st.markdown("#### Demand vs. current availability")
            render_inventory_comparison_chart(rows)
            st.caption("Values are read from the synthetic inventory ledger; no forecast is included.")

    filter_text = st.text_input(
        "Filter inventory by material name or ID",
        key="inventory_overview_filter",
        placeholder="Search materials",
    ).strip().lower()
    visible_rows = [
        row
        for row in rows
        if not filter_text
        or filter_text in row["product_name"].lower()
        or filter_text in row["product_id"].lower()
    ]
    render_inventory_records(
        visible_rows,
        (
            ("Product", "product_name"),
            ("SKU", "product_id"),
            ("Physical", "physical_stock"),
            ("Available", "available_stock"),
            ("Reserved", "reserved_stock"),
            ("Allocated to date", "allocated_to_date"),
            ("Collected", "collected_stock"),
            ("Recovered", "recovered_stock"),
            ("Registered demand", "registered_demand"),
            ("Unallocated", "unallocated_demand"),
            ("Shortage", "shortage_quantity"),
            ("Confirmed incoming", "confirmed_incoming"),
            ("Future shortage", "potential_future_shortage"),
        ),
    )
    recommendations = build_reorder_recommendations(visible_rows)
    st.markdown("#### Stockout signals & reorder recommendations")
    render_inventory_records(
        recommendations,
        (
            ("Product", "product_name"),
            ("SKU", "product_id"),
            ("Available", "available_stock"),
            ("Days of cover", "days_of_cover"),
            ("Lead time", "lead_time_days"),
            ("Reorder point", "reorder_point"),
            ("Suggested quantity", "suggested_replenishment"),
            ("Status", "status"),
        ),
    )
    st.caption(
        "Shortage is calculated against unallocated registered demand: "
        "max(0, unallocated demand − available stock). Confirmed incoming supply is "
        "forecast-only until a manager records physical receipt. Reorder quantities use "
        "synthetic catalog targets and never create purchase orders."
    )


def render_inventory_comparison_chart(rows: list[dict[str, Any]]) -> None:
    max_value = max(
        (
            max(row["available_stock"], row["unallocated_demand"])
            for row in rows
        ),
        default=1,
    )
    scale = 280 / max(max_value, 1)
    chart_rows = []
    for index, row in enumerate(rows):
        y = 24 + index * 48
        available = max(row["available_stock"], 0)
        demand = max(row["unallocated_demand"], 0)
        available_width = available * scale
        demand_width = demand * scale
        product_name = html.escape(str(row["product_name"]))
        product_id = html.escape(str(row["product_id"]))
        chart_rows.append(
            f'<g><text x="8" y="{y + 13}" class="chart-product">{product_name}</text>'
            f'<text x="8" y="{y + 29}" class="chart-sku">{product_id}</text>'
            f'<rect x="190" y="{y}" width="280" height="10" rx="5" class="chart-track"/>'
            f'<rect x="190" y="{y}" width="{available_width:.1f}" height="10" rx="5" '
            'class="chart-available"/>'
            f'<text x="{198 + available_width:.1f}" y="{y + 9}" class="chart-value">'
            f"{available}</text>"
            f'<rect x="190" y="{y + 17}" width="280" height="10" rx="5" class="chart-track"/>'
            f'<rect x="190" y="{y + 17}" width="{demand_width:.1f}" height="10" rx="5" '
            'class="chart-demand"/>'
            f'<text x="{198 + demand_width:.1f}" y="{y + 26}" class="chart-value">'
            f"{demand}</text></g>"
        )
    svg_height = 35 + len(rows) * 48
    st.markdown(
        '<div class="inventory-chart"><div class="chart-legend">'
        '<span><i class="legend-available"></i>Net available</span>'
        '<span><i class="legend-demand"></i>Unallocated demand</span></div>'
        f'<svg role="img" aria-label="Inventory availability compared with unallocated demand" '
        f'viewBox="0 0 540 {svg_height}" preserveAspectRatio="xMinYMin meet">'
        f'{"".join(chart_rows)}</svg></div>',
        unsafe_allow_html=True,
    )


def render_window_configuration(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    disabled: bool,
) -> None:
    st.markdown("#### Configure a distribution window")
    st.caption(
        "Deadlines, allocation policy, partial fulfilment, urgency, and recovery rules "
        "must be explicitly configured before the related operation is enabled."
    )
    current_date = st.session_state.get("inventory_window_date", date.today() + timedelta(days=1))
    if not isinstance(current_date, date):
        current_date = date.today() + timedelta(days=1)
    existing = store.get_window(current_date.isoformat())
    with st.form("inventory_window_form"):
        distribution_date = st.date_input(
            "Distribution date",
            value=current_date,
            key="inventory_window_date",
            disabled=disabled,
        )
        existing = store.get_window(distribution_date.isoformat())
        registration_default = (
            date.fromisoformat(existing["registration_deadline"])
            if existing else min(date.today(), distribution_date)
        )
        collection_default = (
            date.fromisoformat(existing["collection_deadline"])
            if existing else distribution_date + timedelta(days=1)
        )
        registration_deadline = st.date_input(
            "Registration deadline",
            value=registration_default,
            key=f"registration_deadline_{distribution_date.isoformat()}",
            disabled=disabled,
        )
        collection_deadline = st.date_input(
            "Collection deadline",
            value=collection_default,
            key=f"collection_deadline_{distribution_date.isoformat()}",
            disabled=disabled,
        )
        policies = ("FIFO", "PRIORITY", "PROPORTIONAL")
        selected_policy = existing["allocation_policy"] if existing else None
        policy_index = policies.index(selected_policy) if selected_policy in policies else None
        policy = st.selectbox(
            "Allocation policy (required)",
            options=policies,
            index=policy_index,
            placeholder="Choose a policy; none is silently selected",
            key=f"allocation_policy_{distribution_date.isoformat()}",
            disabled=disabled,
            format_func=lambda value: {
                "FIFO": "First registered, first served",
                "PRIORITY": "Verified priority, then registration time",
                "PROPORTIONAL": "Proportional allocation",
            }[value],
        )
        default_partial = bool(existing["allow_partial"]) if existing else False
        allow_partial = st.checkbox(
            "Permit partial fulfilment",
            value=(True if policy == "PROPORTIONAL" else default_partial),
            key=f"allow_partial_{distribution_date.isoformat()}",
            disabled=disabled or policy == "PROPORTIONAL",
        )
        priority_definition = st.text_area(
            "Urgency / priority definitions (required for priority policy)",
            value=existing["priority_definition"] if existing else "",
            key=f"priority_definition_{distribution_date.isoformat()}",
            placeholder="Define standard, priority, and urgent criteria.",
            disabled=disabled or policy != "PRIORITY",
        )
        st.caption("Priority ties use registration time (FIFO); this tie-breaker is fixed and visible.")
        recovery_policy = st.text_area(
            "Reservation recovery policy (required)",
            value=existing["recovery_policy"] if existing else "",
            key=f"recovery_policy_{distribution_date.isoformat()}",
            placeholder="Define when an expired reservation may be reviewed for release.",
            disabled=disabled,
        )
        submitted = st.form_submit_button(
            "Review and save distribution window",
            type="primary",
            disabled=disabled,
            use_container_width=True,
        )
    if submitted:
        if not policy:
            render_notice("Select an allocation policy; the system will not choose one implicitly.", "error")
            return
        instruction = (
            f"Configure distribution on {distribution_date.isoformat()}; registrations close "
            f"{registration_deadline.isoformat()}; collection closes {collection_deadline.isoformat()}; "
            f"allocation policy is {policy}; partial fulfilment is "
            f"{'permitted' if allow_partial else 'not permitted'}; "
            f"priority definition: {priority_definition.strip() or 'not applicable'}; "
            f"recovery policy: {recovery_policy.strip()}."
        )
        queue_inventory_action(
            engine,
            connected,
            "configure_window",
            instruction,
            {
                "distribution_date": distribution_date.isoformat(),
                "registration_deadline": registration_deadline.isoformat(),
                "collection_deadline": collection_deadline.isoformat(),
                "allocation_policy": policy,
                "allow_partial": allow_partial,
                "priority_definition": priority_definition,
                "tie_breaker": "FIFO",
                "recovery_policy": recovery_policy,
            },
        )

    windows = store.list_windows()
    if windows:
        st.markdown("**Configured windows**")
        render_inventory_records(
            windows,
            (
                ("Distribution", "distribution_date"),
                ("Register by", "registration_deadline"),
                ("Collect by", "collection_deadline"),
                ("Policy", "allocation_policy"),
                ("Partial", "allow_partial"),
                ("Recovery policy", "recovery_policy"),
            ),
        )


def render_customer_registration(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    disabled: bool,
) -> None:
    products = store.list_products()
    if not products:
        render_notice("No synthetic products are configured.", "error")
        return
    product_by_id = {item["product_id"]: item for item in products}
    with st.form("customer_registration_form"):
        customer_id = st.text_input(
            "Customer ID",
            placeholder="Example: C-1042",
            disabled=disabled,
        )
        customer_name = st.text_input(
            "Customer name",
            placeholder="Name for this demonstration",
            disabled=disabled,
        )
        distribution_date = st.date_input(
            "Required distribution date",
            value=date.today() + timedelta(days=1),
            key="customer_distribution_date",
            disabled=disabled,
        )
        window = store.get_window(distribution_date.isoformat())
        product_id = st.selectbox(
            "Required product",
            options=list(product_by_id),
            format_func=lambda key: f"{product_by_id[key]['name']} · {key}",
            disabled=disabled,
        )
        quantity = st.number_input(
            "Required quantity",
            min_value=1,
            max_value=100000,
            value=1,
            step=1,
            disabled=disabled,
        )
        priority_enabled = bool(window and window["allocation_policy"] == "PRIORITY")
        urgency = st.selectbox(
            "Urgency",
            options=("standard", "priority", "urgent"),
            format_func=lambda value: value.title(),
            disabled=disabled or not priority_enabled,
            key=f"registration_urgency_{distribution_date.isoformat()}",
        )
        if window and window["allocation_policy"] == "PROPORTIONAL":
            partial_options = ("Yes",)
            partial_index = 0
            partial_disabled = True
        elif window and window["allow_partial"]:
            partial_options = ("No", "Yes")
            partial_index = 0
            partial_disabled = disabled
        else:
            partial_options = ("No",)
            partial_index = 0
            partial_disabled = True
        partial_choice = st.selectbox(
            "Is partial fulfilment acceptable?",
            options=partial_options,
            index=partial_index,
            disabled=partial_disabled,
            key=f"registration_partial_{distribution_date.isoformat()}",
        )
        instruction = st.text_area(
            "Customer instruction (optional; checked by PS-6)",
            height=85,
            placeholder="Describe the request in your own words, e.g. 'Please reserve exactly 8 units for Friday.'",
            disabled=disabled,
        )
        if window:
            st.caption(
                f"Configured deadline: {window['registration_deadline']} · "
                f"Allocation: {window['allocation_policy']} · "
                f"Collection deadline: {window['collection_deadline']}"
            )
        else:
            st.warning("No manager-configured window exists for this date. Registration stays disabled.")
        submitted = st.form_submit_button(
            "Check intent and register demand",
            type="primary",
            disabled=disabled,
            use_container_width=True,
        )
    if not submitted:
        return
    if not window:
        render_notice("Configure this distribution window before accepting demand.", "error")
        return
    exact_instruction = instruction.strip() or (
        f"Register exactly {int(quantity)} {product_by_id[product_id]['name']} "
        f"for customer {customer_id.strip()} on {distribution_date.isoformat()}."
    )
    payload = {
        "customer_id": customer_id,
        "customer_name": customer_name,
        "product_id": product_id,
        "quantity": int(quantity),
        "distribution_date": distribution_date.isoformat(),
        "urgency": urgency,
        "partial_allowed": partial_choice == "Yes",
        "instruction": exact_instruction,
        "idempotency_key": st.session_state.inventory_registration_token,
    }
    queue_inventory_action(engine, connected, "register", exact_instruction, payload)


def render_registration_list(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    disabled: bool,
) -> None:
    products = store.list_products()
    if not products:
        return
    selected_product = st.selectbox(
        "Filter product",
        options=["All products"] + [item["product_id"] for item in products],
        format_func=lambda value: (
            "All products" if value == "All products"
            else f"{next(item['name'] for item in products if item['product_id'] == value)} · {value}"
        ),
        key="registration_list_product",
    )
    distribution_filter = st.date_input(
        "Filter distribution date",
        value=date.today() + timedelta(days=1),
        key="registration_list_date",
    )
    rows = store.list_registrations(
        None if selected_product == "All products" else selected_product,
        distribution_filter.isoformat(),
    )
    render_inventory_records(
        rows,
        (
            ("Registration", "registration_id"),
            ("Customer", "display_name"),
            ("Customer ID", "customer_id"),
            ("Product", "product_name"),
            ("Requested", "requested_quantity"),
            ("Allocated", "allocated_quantity"),
            ("Collected", "collected_quantity"),
            ("Unallocated", "unallocated_quantity"),
            ("Date", "distribution_date"),
            ("Urgency", "urgency"),
            ("Status", "status"),
        ),
    )
    for row in rows:
        with st.expander(f"{row['registration_id']} · {row['display_name']}"):
            st.markdown(f"**Instruction:** {row['instruction'] or '—'}")
            modify_tab, cancel_tab = st.tabs(("Modify", "Cancel"))
            with modify_tab:
                with st.form(f"modify_registration_{row['registration_id']}"):
                    revised_quantity = st.number_input(
                        "Revised quantity",
                        min_value=1,
                        value=max(1, int(row["requested_quantity"])),
                        step=1,
                        key=f"modify_qty_{row['registration_id']}",
                        disabled=disabled,
                    )
                    revised_date = st.date_input(
                        "Revised distribution date",
                        value=date.fromisoformat(row["distribution_date"]),
                        key=f"modify_date_{row['registration_id']}",
                        disabled=disabled,
                    )
                    revised_urgency = st.selectbox(
                        "Revised urgency",
                        options=("standard", "priority", "urgent"),
                        index=("standard", "priority", "urgent").index(row["urgency"]),
                        key=f"modify_urgency_{row['registration_id']}",
                        disabled=disabled,
                    )
                    revised_partial = st.checkbox(
                        "Partial fulfilment acceptable",
                        value=bool(row["partial_allowed"]),
                        key=f"modify_partial_{row['registration_id']}",
                        disabled=disabled,
                    )
                    modify = st.form_submit_button(
                        "Check intent and modify",
                        disabled=disabled,
                    )
                if modify:
                    instruction = (
                        f"Modify registration {row['registration_id']} to quantity "
                        f"{int(revised_quantity)} for {revised_date.isoformat()}, "
                        f"urgency {revised_urgency}, partial fulfilment "
                        f"{'allowed' if revised_partial else 'not allowed'}."
                    )
                    queue_inventory_action(
                        engine,
                        connected,
                        "modify_registration",
                        instruction,
                        {
                            "registration_id": row["registration_id"],
                            "quantity": int(revised_quantity),
                            "distribution_date": revised_date.isoformat(),
                            "urgency": revised_urgency,
                            "partial_allowed": revised_partial,
                        },
                    )
            with cancel_tab:
                st.caption("Cancellation is subject to the configured registration deadline.")
                if st.button(
                    "Check intent and cancel",
                    key=f"cancel_registration_{row['registration_id']}",
                    disabled=disabled,
                ):
                    instruction = f"Cancel registration {row['registration_id']} for {row['display_name']}."
                    queue_inventory_action(
                        engine,
                        connected,
                        "cancel_registration",
                        instruction,
                        {
                            "registration_id": row["registration_id"],
                            "has_allocations": bool(row["allocated_quantity"]),
                            "today": date.today().isoformat(),
                            "request": instruction,
                            "idempotency_key": uuid.uuid4().hex,
                        },
                    )


def render_allocation_workflow(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    disabled: bool,
) -> None:
    products = store.list_products()
    if not products:
        render_notice("No synthetic products are configured.", "error")
        return
    product_by_id = {item["product_id"]: item for item in products}
    left, right = st.columns(2)
    with left:
        product_id = st.selectbox(
            "Allocation product",
            options=list(product_by_id),
            format_func=lambda key: f"{product_by_id[key]['name']} · {key}",
            key="allocation_product",
            disabled=disabled,
        )
    with right:
        distribution_date = st.date_input(
            "Allocation distribution date",
            value=date.today() + timedelta(days=1),
            key="allocation_date",
            disabled=disabled,
        )
    if st.button(
        "Calculate policy-based allocation preview",
        key="allocation_preview_button",
        disabled=disabled,
    ):
        try:
            st.session_state.inventory_allocation_preview = store.allocation_preview(
                product_id,
                distribution_date.isoformat(),
            )
        except InventoryStoreError as exc:
            render_notice(str(exc), "error")

    preview = st.session_state.get("inventory_allocation_preview")
    if preview and (
        preview["product_id"] != product_id
        or preview["distribution_date"] != distribution_date.isoformat()
    ):
        preview = None
        st.session_state.inventory_allocation_preview = None
    if preview:
        st.markdown(
            f"**Policy:** {preview['policy']} · **Available at preview:** "
            f"{preview['available_at_preview']} · **Allocate:** {preview['total_allocated']} · "
            f"**Wait list:** {preview['total_waiting']}"
        )
        st.caption(preview["risk_reason"])
        render_inventory_records(
            preview["lines"],
            (
                ("Registration", "registration_id"),
                ("Customer", "customer_name"),
                ("Requested remaining", "requested_remaining"),
                ("Allocate", "allocate_quantity"),
                ("Wait list", "unfulfilled_quantity"),
                ("Urgency", "urgency"),
                ("Reason", "reason"),
            ),
        )
        if st.button(
            "Check intent and create allocation proposal",
            type="primary",
            key="create_allocation_proposal",
            disabled=disabled or preview["total_allocated"] <= 0,
        ):
            instruction = (
                f"Prepare a manager-reviewable allocation for {product_by_id[product_id]['name']} "
                f"on {distribution_date.isoformat()} using the configured {preview['policy']} policy. "
                "Do not reserve stock until the proposal is approved."
            )
            queue_inventory_action(
                engine,
                connected,
                "allocation_proposal",
                instruction,
                {
                    "product_id": product_id,
                    "distribution_date": distribution_date.isoformat(),
                    "request": instruction,
                    "idempotency_key": uuid.uuid4().hex,
                },
            )


def render_pending_proposals(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    disabled: bool,
) -> None:
    proposals = store.list_proposals()
    if not proposals:
        st.caption("No inventory proposals have been created.")
        return
    st.markdown("#### Manager review queue")
    for proposal in proposals:
        label = (
            f"{proposal['proposal_id']} · {proposal['operation_type'].replace('_', ' ').title()} · "
            f"{proposal['status'].title()}"
        )
        with st.expander(label, expanded=proposal["status"] == "pending"):
            st.caption(
                f"Distribution / review date: {proposal['distribution_date']} · "
                f"Risk: {proposal['risk_level'].upper()} — {proposal['risk_reason']}"
            )
            st.markdown(f"**Request:** {proposal['request']}")
            st.json(proposal["payload"])
            if proposal["status"] != "pending":
                if proposal.get("decided_at"):
                    st.caption(f"Reviewed: {proposal['decided_at']}")
                continue
            approve_col, reject_col = st.columns(2)
            with approve_col:
                if st.button(
                    "Check intent and approve",
                    type="primary",
                    key=f"approve_inventory_{proposal['proposal_id']}",
                    disabled=disabled,
                ):
                    instruction = (
                        f"Approve the {proposal['operation_type']} proposal "
                        f"{proposal['proposal_id']} only after reviewing its recorded quantities, "
                        "risk, policy, and current stock evidence."
                    )
                    queue_inventory_action(
                        engine,
                        connected,
                        "approve_proposal",
                        instruction,
                        {
                            "proposal_id": proposal["proposal_id"],
                            "as_of_date": date.today().isoformat(),
                        },
                    )
            with reject_col:
                with st.form(f"reject_inventory_{proposal['proposal_id']}"):
                    reason = st.text_input(
                        "Reason for rejection",
                        key=f"reject_reason_{proposal['proposal_id']}",
                        disabled=disabled,
                    )
                    reject = st.form_submit_button(
                        "Check intent and reject",
                        disabled=disabled,
                    )
                if reject:
                    if not reason.strip():
                        render_notice("Provide a reason before rejecting a proposal.", "error")
                    else:
                        instruction = (
                            f"Reject inventory proposal {proposal['proposal_id']} because "
                            f"{reason.strip()}."
                        )
                        queue_inventory_action(
                            engine,
                            connected,
                            "reject_proposal",
                            instruction,
                            {
                                "proposal_id": proposal["proposal_id"],
                                "reason": reason,
                            },
                        )


def render_reservation_workflow(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    disabled: bool,
) -> None:
    reservations = store.list_reservations()
    if not reservations:
        st.caption("Approved allocations will appear here as reservations.")
        return
    render_inventory_records(
        reservations,
        (
            ("Reservation", "reservation_id"),
            ("Customer", "display_name"),
            ("Product", "product_name"),
            ("Allocated", "allocated_quantity"),
            ("Collected", "collected_quantity"),
            ("Remaining reserved", "remaining_reserved_quantity"),
            ("Collection deadline", "collection_deadline"),
            ("Status", "status"),
        ),
    )
    for reservation in reservations:
        remaining = int(reservation["remaining_reserved_quantity"])
        if remaining <= 0 or reservation["status"] in {"Cancelled", "Expired", "Collected"}:
            continue
        with st.expander(f"Record synthetic collection · {reservation['reservation_id']}"):
            with st.form(f"collect_{reservation['reservation_id']}"):
                quantity = st.number_input(
                    "Collection quantity",
                    min_value=1,
                    max_value=remaining,
                    value=remaining,
                    step=1,
                    key=f"collect_qty_{reservation['reservation_id']}",
                    disabled=disabled,
                )
                submitted = st.form_submit_button(
                    "Check intent and record collection",
                    disabled=disabled,
                )
            if submitted:
                instruction = (
                    f"Record a simulated collection of {int(quantity)} units from reservation "
                    f"{reservation['reservation_id']} for {reservation['display_name']}."
                )
                queue_inventory_action(
                    engine,
                    connected,
                    "collect_reservation",
                    instruction,
                    {
                        "reservation_id": reservation["reservation_id"],
                        "quantity": int(quantity),
                        "idempotency_key": uuid.uuid4().hex,
                    },
                )
    with st.expander("Reservation event history"):
        render_inventory_records(
            store.reservation_history(),
            (
                ("Event", "event_type"),
                ("Reservation", "reservation_id"),
                ("Registration", "registration_id"),
                ("Customer ID", "customer_id"),
                ("Product", "product_name"),
                ("Quantity", "quantity"),
                ("Details", "details"),
                ("When", "created_at"),
            ),
        )


def render_recovery_and_customers(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    disabled: bool,
) -> None:
    st.markdown("#### Expired reservations")
    as_of = st.date_input(
        "Review recovery eligibility as of",
        value=date.today(),
        max_value=date.today(),
        key="recovery_as_of",
        disabled=disabled,
    )
    candidates = store.recovery_candidates(as_of.isoformat())
    if not candidates:
        st.caption("No expired reservation currently qualifies for recovery review.")
    for candidate in candidates:
        with st.expander(
            f"{candidate['reservation_id']} · {candidate['display_name']} · "
            f"{candidate['potentially_recoverable']} units"
        ):
            st.write(
                f"Customer status: **{candidate['customer_status']}** · "
                f"Collection deadline: **{candidate['collection_deadline']}** · "
                f"Product: **{candidate['product_name']}**"
            )
            st.caption(
                "Creating a proposal does not release stock. A manager must review and "
                "approve it after checking customer status and physical stock."
            )
            with st.form(f"recovery_{candidate['reservation_id']}"):
                contact_verified = st.checkbox(
                    f"I verified customer status/contact ({candidate['customer_status']}).",
                    key=f"recovery_contact_{candidate['reservation_id']}",
                    disabled=disabled,
                )
                physical_verified = st.checkbox(
                    "I physically verified that the reserved units remain on hand.",
                    key=f"recovery_stock_{candidate['reservation_id']}",
                    disabled=disabled,
                )
                submitted = st.form_submit_button(
                    "Check intent and propose recovery",
                    disabled=disabled,
                )
            if submitted:
                instruction = (
                    f"Review release of up to {candidate['potentially_recoverable']} expired "
                    f"units from reservation {candidate['reservation_id']} after verifying "
                    "customer status and physical stock."
                )
                queue_inventory_action(
                    engine,
                    connected,
                    "recovery_proposal",
                    instruction,
                    {
                        "reservation_id": candidate["reservation_id"],
                        "as_of_date": as_of.isoformat(),
                        "customer_contact_verified": contact_verified,
                        "physical_stock_verified": physical_verified,
                        "request": instruction,
                        "idempotency_key": uuid.uuid4().hex,
                    },
                )

    st.markdown("#### Synthetic customer status")
    customers = store.list_customers()
    if customers:
        render_inventory_records(
            customers,
            (
                ("Customer ID", "customer_id"),
                ("Name", "display_name"),
                ("Status", "status"),
                ("Created", "created_at"),
            ),
        )
        customer_by_id = {item["customer_id"]: item for item in customers}
        with st.form("customer_status_form"):
            customer_id = st.selectbox(
                "Customer",
                options=list(customer_by_id),
                format_func=lambda key: (
                    f"{customer_by_id[key]['display_name']} · {key}"
                ),
                disabled=disabled,
            )
            status = st.selectbox(
                "Set status",
                options=("active", "inactive"),
                index=0 if customer_by_id[customer_id]["status"] == "active" else 1,
                disabled=disabled,
            )
            submitted = st.form_submit_button(
                "Check intent and update status",
                disabled=disabled,
            )
        if submitted:
            instruction = (
                f"Set synthetic customer {customer_by_id[customer_id]['display_name']} "
                f"({customer_id}) to {status} status."
            )
            queue_inventory_action(
                engine,
                connected,
                "set_customer_status",
                instruction,
                {"customer_id": customer_id, "status": status},
            )


def render_supply_and_commitments(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    disabled: bool,
) -> None:
    products = store.list_products()
    product_by_id = {item["product_id"]: item for item in products}
    if not product_by_id:
        render_notice("No synthetic products are configured.", "error")
        return
    st.markdown("#### Incoming synthetic supply")
    with st.form("incoming_supply_form"):
        supply_product = st.selectbox(
            "Product",
            options=list(product_by_id),
            format_func=lambda key: f"{product_by_id[key]['name']} · {key}",
            key="supply_product",
            disabled=disabled,
        )
        supply_quantity = st.number_input(
            "Expected quantity",
            min_value=1,
            max_value=100000,
            value=1,
            step=1,
            disabled=disabled,
        )
        expected_date = st.date_input(
            "Expected date",
            value=date.today() + timedelta(days=7),
            key="supply_expected_date",
            disabled=disabled,
        )
        confirmed = st.checkbox("Manager-verified incoming supply", disabled=disabled)
        supply_note = st.text_input("Notes", disabled=disabled)
        submitted = st.form_submit_button(
            "Check intent and record incoming supply",
            disabled=disabled,
        )
    if submitted:
        instruction = (
            f"Record {int(supply_quantity)} synthetic units of {product_by_id[supply_product]['name']} "
            f"expected on {expected_date.isoformat()}; confirmed status is {confirmed}."
        )
        queue_inventory_action(
            engine,
            connected,
            "add_supply",
            instruction,
            {
                "product_id": supply_product,
                "quantity": int(supply_quantity),
                "expected_date": expected_date.isoformat(),
                "confirmed": confirmed,
                "note": supply_note,
                "idempotency_key": uuid.uuid4().hex,
            },
        )
    supply_rows = store.list_incoming_supply()
    render_inventory_records(
        supply_rows,
        (
            ("Supply", "supply_id"),
            ("Product", "product_name"),
            ("Quantity", "quantity"),
            ("Expected", "expected_date"),
            ("Status", "status"),
            ("Notes", "note"),
        ),
    )
    for supply in supply_rows:
        if supply["status"] not in {"unconfirmed", "confirmed"}:
            continue
        with st.expander(f"Review supply · {supply['supply_id']} ({supply['status']})"):
            if supply["status"] == "unconfirmed":
                if st.button(
                    "Check intent and confirm supply",
                    key=f"confirm_supply_{supply['supply_id']}",
                    disabled=disabled,
                ):
                    instruction = (
                        f"Confirm the expected synthetic supply {supply['supply_id']} "
                        "after manager verification; do not add it to physical stock yet."
                    )
                    queue_inventory_action(
                        engine,
                        connected,
                        "confirm_supply",
                        instruction,
                        {"supply_id": supply["supply_id"]},
                    )
            else:
                if st.button(
                    "Check intent and record verified receipt",
                    key=f"receive_supply_{supply['supply_id']}",
                    disabled=disabled,
                ):
                    instruction = (
                        f"Record physical receipt of {supply['quantity']} verified synthetic "
                        f"units for supply {supply['supply_id']}."
                    )
                    queue_inventory_action(
                        engine,
                        connected,
                        "receive_supply",
                        instruction,
                        {
                            "supply_id": supply["supply_id"],
                            "idempotency_key": uuid.uuid4().hex,
                        },
                    )

    st.markdown("#### Other stock commitments")
    with st.form("other_commitment_form"):
        commitment_product = st.selectbox(
            "Commitment product",
            options=list(product_by_id),
            format_func=lambda key: f"{product_by_id[key]['name']} · {key}",
            key="commitment_product",
            disabled=disabled,
        )
        commitment_quantity = st.number_input(
            "Committed quantity",
            min_value=1,
            max_value=100000,
            value=1,
            step=1,
            key="commitment_quantity",
            disabled=disabled,
        )
        destination_type = st.selectbox(
            "Destination type",
            options=("", "customer", "order", "reservation"),
            format_func=lambda value: {
                "": "Choose a destination",
                "customer": "Customer",
                "order": "Order / registration",
                "reservation": "Reservation",
            }[value],
            key="commitment_destination_type",
            disabled=disabled,
        )
        destination_reference = st.text_input(
            "Destination reference",
            placeholder="Customer ID, registration ID, or reservation ID",
            help=(
                "Order references use existing registration IDs because this schema "
                "does not define a separate orders table."
            ),
            key="commitment_destination_reference",
            disabled=disabled,
        )
        description = st.text_input(
            "Description (optional)",
            placeholder="Optional purpose or context",
            disabled=disabled,
        )
        submitted = st.form_submit_button(
            "Check intent and add commitment",
            disabled=disabled,
        )
    if submitted:
        product_name = product_by_id[commitment_product]["name"]
        instruction = (
            f"Request a commitment of {int(commitment_quantity)} "
            f"{'unit' if int(commitment_quantity) == 1 else 'units'} of {product_name}."
        )
        if destination_type and destination_reference.strip():
            instruction += (
                f" Destination: {destination_type} reference "
                f"{destination_reference.strip()}."
            )
        else:
            instruction += " Destination is not specified."
        if description.strip():
            instruction += f" Purpose: {description.strip()}."
        queue_inventory_action(
            engine,
            connected,
            "add_commitment",
            instruction,
            {
                "product_id": commitment_product,
                "quantity": int(commitment_quantity),
                "description": description.strip(),
                "idempotency_key": uuid.uuid4().hex,
                "destination_type": destination_type,
                "destination_reference": destination_reference.strip(),
            },
        )
    commitments = store.list_other_commitments()
    render_inventory_records(
        commitments,
        (
            ("Commitment", "commitment_id"),
            ("Product", "product_name"),
            ("Destination", "destination_label"),
            ("Description", "description"),
            ("Committed", "quantity"),
            ("Remaining", "remaining_quantity"),
        ),
    )
    for commitment in commitments:
        with st.expander(f"Release commitment · {commitment['commitment_id']}"):
            with st.form(f"release_commitment_{commitment['commitment_id']}"):
                release_quantity = st.number_input(
                    "Quantity to release",
                    min_value=1,
                    max_value=int(commitment["remaining_quantity"]),
                    value=int(commitment["remaining_quantity"]),
                    step=1,
                    key=f"release_qty_{commitment['commitment_id']}",
                    disabled=disabled,
                )
                release = st.form_submit_button(
                    "Check intent and release",
                    disabled=disabled,
                )
            if release:
                instruction = (
                    f"Release {int(release_quantity)} units from commitment "
                    f"{commitment['commitment_id']}."
                )
                queue_inventory_action(
                    engine,
                    connected,
                    "release_commitment",
                    instruction,
                    {
                        "commitment_id": commitment["commitment_id"],
                        "quantity": int(release_quantity),
                        "idempotency_key": uuid.uuid4().hex,
                    },
                )


def render_reconciliation_and_audit(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    disabled: bool,
) -> None:
    products = store.list_products()
    product_by_id = {item["product_id"]: item for item in products}
    st.markdown("#### Daily physical reconciliation")
    if not product_by_id:
        render_notice("No synthetic products are configured.", "error")
    else:
        product_id = st.selectbox(
            "Reconciliation product",
            options=list(product_by_id),
            format_func=lambda key: f"{product_by_id[key]['name']} · {key}",
            key="reconciliation_product",
            disabled=disabled,
        )
        close_date = st.date_input(
            "Close date",
            value=date.today(),
            key="reconciliation_date",
            disabled=disabled,
        )
        try:
            snapshot = store.daily_snapshot(product_id, close_date.isoformat())
        except InventoryStoreError as exc:
            snapshot = None
            render_notice(str(exc), "error")
        if snapshot:
            with st.form("daily_reconciliation_form"):
                verified_physical = st.number_input(
                    "Verified physical count",
                    min_value=0,
                    max_value=1000000,
                    value=int(snapshot["calculated_closing"]),
                    step=1,
                    disabled=disabled,
                )
                explanation = st.text_area(
                    "Explain any discrepancy",
                    disabled=disabled,
                )
                submitted = st.form_submit_button(
                    "Check intent and reconcile",
                    disabled=disabled,
                )
            if submitted:
                if (
                    int(verified_physical) != snapshot["calculated_closing"]
                    and not explanation.strip()
                ):
                    render_notice(
                        "Explain the physical-count discrepancy before submitting.",
                        "error",
                    )
                else:
                    instruction = (
                        f"Reconcile {product_by_id[product_id]['name']} on {close_date.isoformat()} "
                        f"to a manager-verified physical count of {int(verified_physical)} units. "
                        f"Discrepancy explanation: {explanation.strip() or 'none'}."
                    )
                    queue_inventory_action(
                        engine,
                        connected,
                        "daily_close",
                        instruction,
                        {
                            "product_id": product_id,
                            "close_date": close_date.isoformat(),
                            "verified_physical": int(verified_physical),
                            "explanation": explanation,
                            "idempotency_key": uuid.uuid4().hex,
                        },
                    )
            st.caption(
                f"Opening {snapshot['opening_stock']} · receipts {snapshot['confirmed_receipts']} · "
                f"collections {snapshot['collected_quantity']} · calculated close "
                f"{snapshot['calculated_closing']} · allocated {snapshot['allocated_quantity']} · "
                f"released {snapshot['released_quantity']}"
            )

    st.markdown("#### Historical daily closings")
    render_inventory_records(
        store.daily_closings(),
        (
            ("Date", "close_date"),
            ("Product", "product_id"),
            ("Opening", "opening_stock"),
            ("Receipts", "confirmed_receipts"),
            ("Allocated", "allocated_quantity"),
            ("Collected", "collected_quantity"),
            ("Released", "released_quantity"),
            ("Adjustment", "adjustment_quantity"),
            ("Calculated", "calculated_closing"),
            ("Verified", "verified_closing"),
            ("Next opening", "next_day_opening"),
        ),
    )
    with st.expander("Stock ledger"):
        render_inventory_records(
            store.stock_ledger(),
            (
                ("Movement", "movement_id"),
                ("Product", "product_id"),
                ("Type", "movement_type"),
                ("Physical Δ", "physical_delta"),
                ("Reserved Δ", "reserved_delta"),
                ("Reference", "reference_id"),
                ("Effective date", "effective_date"),
                ("Note", "note"),
                ("Recorded", "created_at"),
            ),
        )
    with st.expander("Audit history"):
        render_inventory_records(
            store.audit_history(),
            (
                ("Action", "action"),
                ("Entity", "entity_id"),
                ("Details", "details"),
                ("Recorded", "created_at"),
            ),
        )


def run_inventory_analysis(
    store: InventoryStore,
    request: str,
    confirmed_intent: str | None = None,
) -> InventoryDecisionPack:
    pack = build_inventory_decision_pack(store, (confirmed_intent or request).strip())
    st.session_state.inventory_analysis_pack = pack
    st.session_state.inventory_analysis_pending = None
    return pack


def queue_inventory_analysis(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
    request: str,
) -> None:
    st.session_state.inventory_analysis_pack = None
    st.session_state.inventory_analysis_pending = None
    request = request.strip()
    if not request:
        render_notice("Describe the inventory request to validate.", "error")
        return
    if not ensure_model_available(connected):
        return

    with st.spinner("PS-6 is checking the inventory request for ambiguity..."):
        result = engine.detect_ambiguity(
            request,
            user_id="mentor_inventory_analyst",
        )
    if result.error:
        render_notice(
            f"PS-6 could not verify this request; no validation was generated. {result.error}",
            "error",
        )
        return

    pending = {
        "id": uuid.uuid4().hex[:10],
        "request": request,
        "result": result.to_dict(),
    }
    if result.is_ambiguous:
        st.session_state.inventory_analysis_pending = pending
        return

    pending["clarified"] = True
    run_inventory_analysis(store, request, request)


def render_inventory_analysis_intent_review(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
) -> None:
    pending = st.session_state.inventory_analysis_pending
    if not pending:
        return

    result = pending["result"]
    st.markdown(
        '<div class="ambiguity-banner"><span class="notice-icon">!</span>'
        '<div><b>PS-6 intent checkpoint</b>'
        '<p>The inventory request is paused. No ledger validation has run yet.</p>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown("**Original request**")
        st.markdown(
            f'<div class="request-preview">{html.escape(pending["request"])}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Literal interpretation**")
        st.write(result.get("literal_meaning", "Not available."))
        confusing_words = result.get("confusing_words", [])
        if confusing_words:
            chips = "".join(
                f'<span class="concept-chip">{html.escape(str(word))}</span>'
                for word in confusing_words
            )
            st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)

        suggestion = result.get("suggested_preference")
        if suggestion:
            st.info(
                "Preference memory suggests "
                f"“{suggestion.get('label', 'a previous choice')}” "
                f"({suggestion.get('reason', 'past choices')}). "
                "This is only a hint; it never replaces your confirmation."
            )

        interpretations = [
            Interpretation(**item) for item in result.get("interpretations", [])
        ]
        interp_by_id = {item.id: item for item in interpretations}
        if interpretations:
            mode = st.radio(
                "How would you like to clarify?",
                ("Choose a possible meaning", "Explain it manually"),
                horizontal=True,
                key=f"inventory_analysis_mode_{pending['id']}",
            )
        else:
            mode = "Explain it manually"
            st.caption("No interpretations were returned. A manual clarification is available.")

        if mode == "Choose a possible meaning" and interpretations:
            selected_id = st.radio(
                "Choose the intended meaning",
                options=[item.id for item in interpretations],
                format_func=lambda option_id: interp_by_id[option_id].label,
                index=None,
                key=f"inventory_analysis_interpretation_{pending['id']}",
            )
            if selected_id:
                st.caption(interp_by_id[selected_id].description)
            clarification = st.text_area(
                "Add the missing details",
                key=f"inventory_analysis_details_{pending['id']}",
                placeholder="Specify the SKU, quantity, date, or policy you intended.",
            )
        else:
            selected_id = None
            clarification = st.text_area(
                "Your intended meaning",
                key=f"inventory_analysis_manual_{pending['id']}",
                placeholder="Explain the inventory request, including SKU, quantity, and date.",
            )

        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            confirm = st.button(
                "Confirm intent and validate",
                type="primary",
                width="stretch",
                key=f"inventory_analysis_confirm_{pending['id']}",
            )
        with cancel_col:
            cancel = st.button(
                "Cancel request",
                width="stretch",
                key=f"inventory_analysis_cancel_{pending['id']}",
            )

        if cancel:
            st.session_state.inventory_analysis_pending = None
            render_notice("Inventory validation cancelled.", "warning")
            st.rerun()

        if confirm:
            clarification = clarification.strip()
            if not clarification:
                render_notice("Provide the missing intent details before continuing.", "error")
                return
            selected = interp_by_id.get(selected_id) if selected_id else None
            if selected_id and selected is None:
                render_notice("That interpretation is no longer available.", "error")
                return
            if selected and check_interpretation_conflict(selected, clarification):
                render_notice(
                    "The clarification conflicts with the selected meaning. "
                    "Choose another meaning or revise the details.",
                    "error",
                )
                return
            if not ensure_model_available(connected):
                return
            confirmed_intent = compose_confirmed_intent(
                pending["request"],
                clarification,
                selected,
            )
            run_inventory_analysis(store, pending["request"], confirmed_intent)
            st.rerun()


def render_inventory_decision_pack(pack: InventoryDecisionPack) -> None:
    metric_columns = st.columns(4)
    metric_columns[0].metric("Risk", pack.risk_level.upper())
    metric_columns[1].metric("Findings", len(pack.findings))
    metric_columns[2].metric("Products checked", len(pack.products))
    metric_columns[3].metric("Windows checked", len(pack.windows))

    if pack.findings:
        rows = [
            {
                "Severity": finding.severity.upper(),
                "Code": finding.code,
                "Finding": finding.message,
            }
            for finding in pack.findings
        ]
        render_data_table(rows)
    else:
        st.success("No ledger validation issues were found for this request.")

    if pack.products:
        st.markdown("**Products referenced by the ledger**")
        product_rows = [
            {
                "Product": product.get("product_id", ""),
                "Name": product.get("product_name", ""),
                "Physical": product.get("physical_stock", 0),
                "Available": product.get("available_stock", 0),
                "Reserved": product.get("reserved_stock", 0),
                "Registered demand": product.get("registered_demand", 0),
            }
            for product in pack.products
        ]
        render_data_table(product_rows)

    if pack.recommendation:
        st.info(pack.recommendation)
    st.caption(
        "Deterministic, read-only ledger check. It never changes stock and never "
        "replaces the PS-6 confirmation above."
    )


def render_inventory_analysis_panel(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
) -> None:
    pending = st.session_state.inventory_analysis_pending
    pack = st.session_state.inventory_analysis_pack
    with st.expander(
        "Inventory decision pack · validate a request before acting",
        expanded=bool(pending or pack),
    ):
        st.caption(
            "PS-6 checks the instruction first. The ledger then verifies product IDs, "
            "quantities, stock balances, dates, and allocation policies."
        )
        with st.form("inventory_analysis_form"):
            request = st.text_area(
                "Inventory request",
                placeholder=(
                    "Example: Reserve 2 units of KB-204 for 2026-12-10 under the "
                    "configured priority policy."
                ),
                key="inventory_analysis_request",
            )
            submitted = st.form_submit_button(
                "Check request",
                type="primary",
                width="stretch",
            )
        if submitted:
            queue_inventory_analysis(engine, store, connected, request)

        if st.session_state.inventory_analysis_pending:
            render_inventory_analysis_intent_review(engine, store, connected)
        if st.session_state.inventory_analysis_pack:
            render_inventory_decision_pack(st.session_state.inventory_analysis_pack)


def render_inventory_workspace(
    engine: AmbiguityFirewallEngine,
    store: InventoryStore,
    connected: bool,
) -> None:
    disabled = st.session_state.inventory_pending is not None
    if st.session_state.inventory_flash:
        message, kind = st.session_state.inventory_flash
        render_notice(message, kind)
        st.session_state.inventory_flash = None
    st.markdown('<div class="eyebrow">02 / SMART INVENTORY INTELLIGENCE</div>',
                unsafe_allow_html=True)
    st.markdown('<h2 class="workspace-title">See stock pressure before it becomes a surprise</h2>',
                unsafe_allow_html=True)
    st.markdown(
        '<p class="workspace-copy">Persistent synthetic inventory, ledger-backed availability, '
        'policy-based allocation, and manager-reviewed recovery.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="synthetic-banner"><span class="notice-icon">i</span>'
        '<span>DEMO DATA ONLY · All products, customers, and movements are synthetic. '
        'No purchase orders, supplier contacts, or external actions are created.</span></div>',
        unsafe_allow_html=True,
    )
    render_inventory_overview(store)
    render_inventory_intent_review(store)
    render_inventory_analysis_panel(engine, store, connected)

    demand_tab, allocation_tab, recovery_tab, supply_tab, audit_tab = st.tabs(
        ("Policies & demand", "Allocation & reservations", "Recovery & customers",
         "Supply & commitments", "Reconciliation & audit")
    )
    with demand_tab:
        render_window_configuration(engine, store, connected, disabled)
        st.divider()
        render_customer_registration(engine, store, connected, disabled)
        st.divider()
        render_registration_list(engine, store, connected, disabled)
    with allocation_tab:
        render_allocation_workflow(engine, store, connected, disabled)
        st.divider()
        render_pending_proposals(engine, store, connected, disabled)
        st.divider()
        render_reservation_workflow(engine, store, connected, disabled)
        st.markdown("#### Waiting list")
        render_inventory_records(
            store.waiting_list(),
            (
                ("Position", "position"),
                ("Customer", "display_name"),
                ("Product", "product_name"),
                ("Requested", "requested_quantity"),
                ("Fulfilled", "fulfilled_quantity"),
                ("Remaining", "remaining_quantity"),
                ("Priority", "priority"),
                ("Status", "status"),
            ),
        )
    with recovery_tab:
        render_recovery_and_customers(engine, store, connected, disabled)
    with supply_tab:
        render_supply_and_commitments(engine, store, connected, disabled)
    with audit_tab:
        render_reconciliation_and_audit(engine, store, connected, disabled)


def create_proposal(
    engine: AmbiguityFirewallEngine,
    original_request: str,
    clarified_intent: str,
    store: InventoryStore | None = None,
) -> bool:
    st.session_state.mentor_proposal = None
    st.session_state.mentor_proposal_error = None
    instruction = (
        "Prepare a separate, human-reviewable proposal for the requested consequential "
        "action, based only on confirmed intent. This is planning only: do not execute "
        "the action, create a purchase order, call a tool, contact a person, browse, or "
        "modify any external system. Do not invent a deliverable, audience, facts, "
        "scope, or requirements that the user did not confirm. If essential information "
        "is missing, name it and make the first proposed step a focused clarification. "
        "Return only one valid JSON object with exactly these fields: "
        '{"intent_summary":"string","proposed_action":"string",'
        '"proposed_steps":["string"],"rationale":"string","expected_outcome":"string",'
        '"risk_level":"low|medium|high","assumptions":["string"],'
        '"risks_or_uncertainties":["string"],"human_approval_scope":"string",'
        '"human_review_required":true}. '
        "Use concise, specific language. Explain the decision with a short rationale, "
        "not private chain-of-thought. Separate known details from assumptions and "
        "uncertainties. Keep steps proportional to the request. The human approval "
        "scope must say what a reviewer should verify before anything proceeds. "
        "No action happens automatically in this demonstration.\n\n"
        f"Original request: {original_request}\n"
        f"Confirmed intent: {clarified_intent}"
    )
    result = engine.generate_final_answer(instruction)
    if result.get("ok") != "true":
        st.session_state.mentor_proposal_error = result.get(
            "error",
            "The separate action proposal could not be generated.",
        )
        return False

    raw_answer = result.get("answer", "")
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        st.session_state.mentor_proposal_error = (
            "The proposal response was empty. No action was taken."
        )
        return False
    raw_answer = raw_answer.strip()
    try:
        proposal = engine._parse_json_response(raw_answer)
    except ValueError as exc:
        st.session_state.mentor_proposal_error = (
            f"The proposal response was not valid JSON: {exc} No action was taken."
        )
        return False

    if not isinstance(proposal, dict):
        st.session_state.mentor_proposal_error = (
            "The model proposal must be a JSON object. No action was taken."
        )
        return False

    required_text = (
        "intent_summary",
        "proposed_action",
        "rationale",
        "expected_outcome",
        "risk_level",
        "human_approval_scope",
    )
    if any(not isinstance(proposal.get(key), str) or not proposal[key].strip()
           for key in required_text):
        st.session_state.mentor_proposal_error = (
            "The proposal is missing a required text field. No action was taken."
        )
        return False
    for field in ("proposed_steps", "assumptions", "risks_or_uncertainties"):
        value = proposal.get(field)
        if not isinstance(value, list) or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            st.session_state.mentor_proposal_error = (
                f"The proposal's {field.replace('_', ' ')} section is invalid. "
                "No action was taken."
            )
            return False
    if not proposal["proposed_steps"]:
        st.session_state.mentor_proposal_error = (
            "The proposal has no actionable next step. No action was taken."
        )
        return False
    if proposal.get("human_review_required") is not True:
        st.session_state.mentor_proposal_error = (
            "The proposal did not require human review. It was rejected without action."
        )
        return False

    risk_level = proposal["risk_level"].strip().lower()
    if risk_level not in {"low", "medium", "high"}:
        st.session_state.mentor_proposal_error = (
            "The proposal returned an unsupported risk level. No action was taken."
        )
        return False

    proposal_record = {
        "format_version": 3,
        "request": original_request,
        "clarified_intent": clarified_intent,
        "intent_summary": proposal["intent_summary"].strip(),
        "proposed_action": proposal["proposed_action"].strip(),
        "proposed_steps": [step.strip() for step in proposal["proposed_steps"]],
        "rationale": proposal["rationale"].strip(),
        "expected_outcome": proposal["expected_outcome"].strip(),
        "risk_level": risk_level,
        "assumptions": [item.strip() for item in proposal["assumptions"]],
        "risks_or_uncertainties": [
            item.strip() for item in proposal["risks_or_uncertainties"]
        ],
        "human_approval_scope": proposal["human_approval_scope"].strip(),
        "human_review_required": True,
        "status": "Awaiting human approval",
        "proposal_id": uuid.uuid4().hex[:8],
    }
    if store is not None:
        proposal_record["validation"] = validate_action_proposal(
            proposal_record,
            store,
            clarified_intent,
        ).to_dict()
    st.session_state.mentor_proposal = proposal_record
    return True


def prepare_confirmed_answer(
    engine: AmbiguityFirewallEngine,
    original_request: str,
    confirmed_intent: str,
    store: InventoryStore | None = None,
) -> dict[str, Any]:
    task_type = classify_agent_task(original_request, confirmed_intent)
    answer, error, source = generate_actual_answer(
        engine,
        original_request,
        confirmed_intent,
        store,
    )
    result = {
        "id": uuid.uuid4().hex[:10],
        "request": original_request,
        "confirmed_intent": confirmed_intent,
        "task_type": task_type,
        "answer": answer,
        "answer_error": error,
        "answer_source": source,
        "proposal_error": None,
        "image_subject": (
            ""
            if is_inventory_request(f"{original_request}\n{confirmed_intent}")
            else build_image_search_subject(original_request, confirmed_intent)
        ),
    }
    st.session_state.mentor_result = result
    st.session_state.mentor_proposal = None
    st.session_state.mentor_proposal_error = None
    st.session_state.mentor_images = None
    return result


def prepare_action_proposal(
    engine: AmbiguityFirewallEngine,
    result: dict[str, Any],
    store: InventoryStore | None = None,
) -> dict[str, Any]:
    if result["task_type"] == "action":
        created = create_proposal(
            engine,
            result["request"],
            result["confirmed_intent"],
            store,
        )
        if not created:
            result["proposal_error"] = st.session_state.mentor_proposal_error
    st.session_state.mentor_result = result
    return result


def process_confirmed_agent_request(
    engine: AmbiguityFirewallEngine,
    original_request: str,
    confirmed_intent: str,
    store: InventoryStore | None = None,
) -> dict[str, Any]:
    """Generate an answer first, then independently prepare an action proposal if needed."""
    result = prepare_confirmed_answer(
        engine,
        original_request,
        confirmed_intent,
        store,
    )
    return prepare_action_proposal(engine, result, store)


def run_confirmed_agent_request(
    engine: AmbiguityFirewallEngine,
    original_request: str,
    confirmed_intent: str,
    store: InventoryStore | None = None,
) -> dict[str, Any]:
    with st.spinner("Generating the answer to your confirmed request..."):
        result = prepare_confirmed_answer(
            engine,
            original_request,
            confirmed_intent,
            store,
        )
    if result["task_type"] == "action":
        with st.spinner("Preparing a separate action proposal for human review..."):
            result = prepare_action_proposal(engine, result, store)
    return result


def handle_new_agent_request(
    engine: AmbiguityFirewallEngine,
    connected: bool,
    prompt: str,
    store: InventoryStore | None = None,
) -> None:
    prompt = prompt.strip()
    if not prompt:
        render_notice("Describe the task before analyzing intent.", "error")
        return
    if not ensure_model_available(connected):
        return

    archive_current_chat(st.session_state, CHAT_HISTORY_PATH)
    st.session_state.mentor_chat_id = uuid.uuid4().hex

    st.session_state.mentor_result = None
    st.session_state.mentor_proposal = None
    st.session_state.mentor_proposal_error = None
    st.session_state.mentor_images = None
    st.session_state.mentor_pending_intent = None

    with st.spinner("Checking your request for ambiguity..."):
        result = engine.detect_ambiguity(prompt, user_id="mentor_demo_user")

    if result.error:
        render_notice(
            f"Intent analysis failed; no answer or proposal was generated. {result.error}",
            "error",
        )
        return

    if result.is_ambiguous:
        st.session_state.mentor_pending_intent = {
            "id": uuid.uuid4().hex[:10],
            "prompt": prompt,
            "result": result.to_dict(),
        }
        return

    run_confirmed_agent_request(engine, prompt, prompt, store)


def render_pending_intent(
    engine: AmbiguityFirewallEngine,
    connected: bool,
    store: InventoryStore | None = None,
) -> None:
    pending = st.session_state.mentor_pending_intent
    if not pending:
        return

    result = pending["result"]
    st.markdown(
        '<div class="ambiguity-banner"><span class="notice-icon">!</span>'
        '<div><b>Intent needs your confirmation</b>'
        '<p>The request is paused. No answer or action proposal has been generated.</p></div></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown("**Original request**")
        st.markdown(f'<div class="request-preview">{html.escape(pending["prompt"])}</div>',
                    unsafe_allow_html=True)
        st.markdown("**Literal interpretation**")
        st.write(result.get("literal_meaning", "Not available."))
        confusing_words = result.get("confusing_words", [])
        if confusing_words:
            chips = "".join(
                f'<span class="concept-chip">{html.escape(str(word))}</span>'
                for word in confusing_words
            )
            st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)

        interpretations = [
            Interpretation(**item)
            for item in result.get("interpretations", [])
        ]
        interp_by_id = {item.id: item for item in interpretations}
        if interpretations:
            mode = st.radio(
                "How would you like to clarify?",
                ("Choose a possible meaning", "Explain it manually"),
                horizontal=True,
                key=f"agent_mode_{pending['id']}",
            )
        else:
            mode = "Explain it manually"
            st.caption("No interpretations were returned. A manual clarification is available.")

        if mode == "Choose a possible meaning" and interpretations:
            selected_id = st.radio(
                "Choose the intended meaning",
                options=[item.id for item in interpretations],
                format_func=lambda option_id: interp_by_id[option_id].label,
                index=None,
                key=f"agent_interpretation_{pending['id']}",
            )
            selected_description = (
                interp_by_id[selected_id].description if selected_id else ""
            )
            if selected_description:
                st.caption(selected_description)
            clarification = st.text_area(
                "Add the missing details",
                key=f"agent_details_{pending['id']}",
                placeholder="Specify the context, target, or outcome you intended.",
            )
        else:
            selected_id = None
            clarification = st.text_area(
                "Your intended meaning",
                key=f"agent_manual_{pending['id']}",
                placeholder="Explain what you meant, including any important constraints.",
            )

        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            confirm = st.button(
                "Confirm intent and generate answer",
                type="primary",
                use_container_width=True,
                key=f"agent_confirm_{pending['id']}",
            )
        with cancel_col:
            cancel = st.button(
                "Cancel request",
                use_container_width=True,
                key=f"agent_cancel_{pending['id']}",
            )

        if cancel:
            st.session_state.mentor_pending_intent = None
            render_notice("Request cancelled. No answer, proposal, or external action was created.", "warning")
            st.rerun()

        if confirm:
            clarification = clarification.strip()
            if not clarification:
                render_notice("Provide the missing intent details before continuing.", "error")
                return

            selected = interp_by_id.get(selected_id) if selected_id else None
            if selected_id:
                if selected is None:
                    render_notice("That interpretation is no longer available.", "error")
                    return
                if check_interpretation_conflict(selected, clarification):
                    render_notice(
                        "The clarification conflicts with the selected meaning. "
                        "Choose another meaning or revise the details.",
                        "error",
                    )
                    return
            clarified_intent = compose_confirmed_intent(
                pending["prompt"],
                clarification,
                selected,
            )

            if not ensure_model_available(connected):
                return
            st.session_state.mentor_pending_intent = None
            run_confirmed_agent_request(
                engine,
                pending["prompt"],
                clarified_intent,
                store,
            )
            st.rerun()


def render_related_images(result: dict[str, Any]) -> None:
    subject = result.get("image_subject", "")
    st.markdown("#### Related images")
    if not subject:
        st.caption("No clear public image-search topic was found for this request.")
        return

    st.caption(
        f"Topic to search: **{subject}**. Searching sends only this visible topic to "
        "Wikimedia Commons, not your full prompt or generated answer."
    )
    image_result = st.session_state.mentor_images
    if not image_result or image_result.get("subject") != subject:
        if st.button(
            "Find related images on Wikimedia Commons",
            key=f"commons_search_{result['id']}",
        ):
            with st.spinner("Searching Wikimedia Commons and verifying image thumbnails..."):
                image_result = cached_wikimedia_search(subject)
            st.session_state.mentor_images = {"subject": subject, **image_result}
            st.rerun()
        return

    images = image_result.get("images", [])
    if not images:
        render_notice(
            image_result.get("error", "No usable Commons images were found."),
            "warning",
        )
        return

    columns = st.columns(min(len(images), 3))
    for column, image in zip(columns, images):
        with column:
            st.image(image["image_bytes"], use_container_width=True)
            st.caption(f"{image['title']}\nAuthor: {image['author']}\nLicense: {image['license']}")
            st.link_button(
                "Open Commons source",
                image["source_url"],
                use_container_width=True,
            )
            license_url = image.get("license_url", "")
            if license_url.startswith("https://"):
                st.link_button("View license", license_url, use_container_width=True)


def render_agent_result(store: InventoryStore | None = None) -> None:
    result = st.session_state.mentor_result
    if not result:
        return

    st.markdown('<div class="result-label">CONFIRMED USER INTENT</div>',
                unsafe_allow_html=True)
    with st.container(border=True):
        st.write(result["confirmed_intent"])

    st.markdown('<div class="result-label">ANSWER / REQUESTED DRAFT</div>',
                unsafe_allow_html=True)
    if result["answer_error"]:
        render_notice(result["answer_error"], "error")
    else:
        with st.container(border=True):
            st.markdown(result["answer"])
        st.caption(result["answer_source"])

    st.markdown("#### Sources")
    if result["answer_source"] == "Synthetic SQLite inventory ledger":
        st.markdown(
            "- Synthetic inventory ledger in the local demo SQLite database "
            "(read-only for this answer)."
        )
    else:
        st.caption(
            "No external text sources were consulted. Verify time-sensitive claims "
            "before relying on them."
        )
    render_related_images(result)

    if result["task_type"] == "action":
        if result.get("proposal_error"):
            render_notice(
                "The answer above is available, but its separate action proposal failed: "
                + result["proposal_error"],
                "error",
            )
        render_proposal(store)
    else:
        st.caption(
            "This is an answer/content request; no consequential action proposal was created."
        )

    history = st.session_state.mentor_action_history
    if history:
        with st.expander("Demo-local human review history"):
            render_data_table(history)
            st.caption("This review history stays in the current Streamlit session.")


def render_proposal(store: InventoryStore | None = None) -> None:
    proposal = st.session_state.mentor_proposal
    if not proposal:
        return

    current_format = proposal.get("format_version") == 3
    validation = proposal.get("validation")
    if validation is None and store is not None and current_format:
        validation = validate_action_proposal(
            proposal,
            store,
            proposal.get("clarified_intent", ""),
        ).to_dict()
        proposal["validation"] = validation
    risk = proposal["risk_level"]
    status_class = "approved" if proposal["status"].startswith("Approved") else (
        "rejected" if proposal["status"].startswith("Declined") else "pending"
    )
    st.markdown('<div class="result-label">PROPOSED ACTION · HUMAN REVIEW REQUIRED</div>',
                unsafe_allow_html=True)
    if not current_format:
        render_notice(
            "This proposal uses the previous explanation format. Submit the request again "
            "to generate an intent summary, proposed steps, assumptions, and open risks.",
            "warning",
        )
    with st.container(border=True):
        top_col, status_col = st.columns([4, 1])
        with top_col:
            st.markdown("#### Proposed action")
            st.markdown(f'<div class="proposal-action">{html.escape(proposal["proposed_action"])}</div>',
                        unsafe_allow_html=True)
        with status_col:
            st.markdown(
                f'<div class="risk-pill risk-{risk}">RISK · {risk.upper()}</div>'
                f'<div class="approval-pill approval-{status_class}">'
                f'{html.escape(proposal["status"])}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("**What the agent understood**")
        st.write(
            proposal.get(
                "intent_summary",
                "The previous proposal format did not include an intent summary.",
            )
        )
        st.markdown("**Proposed steps**")
        steps = proposal.get("proposed_steps", [])
        for index, step in enumerate(steps, start=1):
            st.markdown(f"{index}. {step}")
        st.markdown("**Why this is proposed**")
        st.write(proposal["rationale"])
        st.markdown("**Expected outcome**")
        st.write(proposal.get("expected_outcome", "Not captured in this proposal."))
        st.markdown("**Assumptions**")
        if proposal["assumptions"]:
            for assumption in proposal["assumptions"]:
                st.markdown(f"- {assumption}")
        else:
            st.caption("No additional assumptions were reported.")
        st.markdown("**Risks and open questions**")
        risks = proposal.get("risks_or_uncertainties", [])
        if risks:
            for risk_item in risks:
                st.markdown(f"- {risk_item}")
        else:
            st.caption(
                "No material risks were reported; verify the proposal before approval."
                if current_format
                else "Risks and open questions were not captured in the previous format."
            )
        st.markdown("**What human approval covers**")
        st.info(
            proposal.get(
                "human_approval_scope",
                "Review the request, intended scope, assumptions, and risks before proceeding.",
            )
        )
        if current_format and validation and validation.get("applicable"):
            st.markdown("**Independent ledger validation**")
            st.caption(validation.get("summary", ""))
            findings = validation.get("findings", [])
            if findings:
                finding_rows = [
                    {
                        "Severity": finding.get("severity", "").upper(),
                        "Code": finding.get("code", ""),
                        "Finding": finding.get("message", ""),
                    }
                    for finding in findings
                ]
                render_data_table(finding_rows)
            if validation.get("blocking"):
                st.error(
                    "Critical ledger findings must be resolved or explicitly acknowledged "
                    "before this proposal can be approved."
                )
            elif findings:
                st.warning("Review the non-blocking ledger findings before approval.")
            else:
                st.success("The proposal is consistent with the current ledger.")
        st.caption(
            "Approval records a decision in this demo only. It does not execute the "
            "proposed steps or cause an external action."
        )
        with st.expander("Request and confirmed intent"):
            st.markdown(f"**Original request:** {proposal['request']}")
            st.markdown(f"**Confirmed intent:** {proposal['clarified_intent']}")

        if proposal["status"] == "Awaiting human approval" and current_format:
            with st.form(f"edit_proposal_{proposal['proposal_id']}"):
                edited_action = st.text_area(
                    "Edit the proposed action before approval",
                    value=proposal["proposed_action"],
                    key=f"edited_action_{proposal['proposal_id']}",
                )
                save_edit = st.form_submit_button("Save proposed-action edit")
            if save_edit:
                try:
                    record_proposal_decision(proposal, "edit", edited_action)
                except ValueError as exc:
                    render_notice(str(exc), "error")
                else:
                    st.rerun()

            acknowledge = True
            if validation and validation.get("blocking"):
                acknowledge = st.checkbox(
                    "I acknowledge the critical ledger findings and want to record "
                    "approval anyway (demo only).",
                    key=f"ack_validation_{proposal['proposal_id']}",
                )
            approve_col, reject_col = st.columns(2)
            with approve_col:
                if st.button(
                    "Approve proposal (demo only)",
                    type="primary",
                    width="stretch",
                    disabled=not acknowledge,
                    key=f"approve_{proposal['proposal_id']}",
                ):
                    record_proposal_decision(proposal, "approve")
                    st.rerun()
            with reject_col:
                if st.button(
                    "Decline proposal",
                    width="stretch",
                    key=f"decline_{proposal['proposal_id']}",
                ):
                    record_proposal_decision(proposal, "decline")
                    st.rerun()
        elif proposal["status"] == "Awaiting human approval":
            st.warning("Regenerate this proposal in the current format before approving it.")
        elif status_class == "approved":
            render_notice(
                "Human approval recorded for this demonstration. No purchase order, external action, or system change occurred.",
                "success",
            )
        else:
            render_notice("Proposal declined. No action was executed.", "warning")

    if st.button("Clear proposal", key=f"clear_proposal_{proposal['proposal_id']}"):
        st.session_state.mentor_proposal = None
        st.rerun()


def start_new_agent_chat() -> None:
    start_new_chat(st.session_state, CHAT_HISTORY_PATH)


def render_agent_history() -> None:
    history = st.session_state.mentor_chat_history
    with st.expander(f"Conversation history ({len(history)})", expanded=False):
        st.caption(
            "Saved locally in mentor_chat_history.json. Select New chat to archive "
            "the current conversation, or open a previous one below."
        )
        if not history:
            st.caption("No archived conversations yet.")
            return
        for entry in history:
            details_col, open_col = st.columns([5, 1])
            with details_col:
                st.markdown(f"**{html.escape(chat_history_label(entry))}**")
                meta = format_chat_timestamp(entry)
                if entry.get("task_type"):
                    meta += f" · {entry['task_type']}"
                if entry.get("proposal_status"):
                    meta += f" · {entry['proposal_status']}"
                st.caption(meta)
            with open_col:
                if st.button(
                    "Open",
                    key=f"open_chat_{entry['id']}",
                    width="stretch",
                ):
                    st.session_state.mentor_restore_chat_pending = entry["id"]
                    st.rerun()
        if st.button("Clear history", key="clear_agent_history", width="stretch"):
            clear_agent_chat_history(st.session_state, CHAT_HISTORY_PATH)
            st.rerun()


def render_human_agent_workspace(
    engine: AmbiguityFirewallEngine,
    connected: bool,
    store: InventoryStore | None,
) -> None:
    if st.session_state.mentor_chat_reset_pending:
        st.session_state.mentor_chat_reset_pending = False
        start_new_agent_chat()
    elif st.session_state.mentor_restore_chat_pending:
        chat_id = st.session_state.mentor_restore_chat_pending
        st.session_state.mentor_restore_chat_pending = None
        restore_chat(st.session_state, chat_id, CHAT_HISTORY_PATH)

    title_col, action_col = st.columns([5, 1])
    with title_col:
        st.markdown('<div class="eyebrow">03 / HUMAN-AGENT INTERACTION</div>',
                    unsafe_allow_html=True)
        st.markdown('<h2 class="workspace-title">Make the agent’s next step visible</h2>',
                    unsafe_allow_html=True)
        st.markdown(
            '<p class="workspace-copy">Get the requested answer or draft first. Consequential '
            'actions are proposed separately with visible risk and human approval; approval '
            'is recorded only inside this demo.</p>',
            unsafe_allow_html=True,
        )
    with action_col:
        if st.button(
            "New chat",
            key="agent_new_chat",
            icon=":material/add_comment:",
            width="stretch",
        ):
            st.session_state.mentor_chat_reset_pending = True
            st.rerun()

    with st.form("agent_request_form"):
        prompt = st.text_area(
            "What would you like the agent to answer or draft?",
            height=120,
            placeholder=(
                "Example: Explain the Jaguar brand, or prepare a report and request "
                "approval before sending it."
            ),
            disabled=st.session_state.mentor_pending_intent is not None,
            key="agent_request",
        )
        submitted = st.form_submit_button(
            "Analyze intent",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.mentor_pending_intent is not None,
        )

    if submitted:
        handle_new_agent_request(engine, connected, prompt, store)

    if st.session_state.mentor_pending_intent:
        render_pending_intent(engine, connected, store)
    render_agent_result(store)
    render_agent_history()


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --bg:#0B1020; --sidebar:#10172A; --card:#151F35; --raised:#1B2942;
          --line:#334155; --white:#FFFFFF; --heading:#F8FAFC; --body:#E2E8F0;
          --secondary:#CBD5E1; --purple:#8B5CF6; --violet:#A78BFA;
          --cyan:#38BDF8; --green:#4ADE80; --amber:#FBBF24; --coral:#FB7185;
        }
        html,body,[class*="css"] { font-family:Inter,'Segoe UI',sans-serif; }
        .stApp {
          color:var(--body);
          background:radial-gradient(ellipse at 68% -10%,#5B21B622,transparent 36%),
                     radial-gradient(ellipse at 8% 52%,#0E749022,transparent 36%),var(--bg);
        }
        [data-testid="stHeader"] { background:#0B1020E8; }
        [data-testid="stSidebar"] { background:var(--sidebar); border-right:1px solid var(--line); }
        [data-testid="stMainBlockContainer"] { max-width:1420px; padding-top:2rem; }
        .stApp h1,.stApp h2,.stApp h3,.stApp h4 {
          color:var(--white)!important; font-family:Inter,'Segoe UI',sans-serif!important;
          font-weight:700!important; letter-spacing:-.035em; line-height:1.2;
        }
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp [data-testid="stCaptionContainer"] p {
          color:var(--body); font-family:'Inter','Manrope',sans-serif!important;
          line-height:1.7;
        }
        .stApp label,.stApp [data-testid="stWidgetLabel"] { color:var(--secondary)!important; }
        .stApp a { color:#60A5FA!important; }
        .brand-lockup { display:flex; align-items:center; gap:11px; padding:5px 8px 26px; }
        .brand-mark {
          display:grid; place-items:center; flex:0 0 42px; height:42px;
          color:#fff; background:linear-gradient(145deg,#8B5CF6,#2563EB);
          border:1px solid #A78BFA; border-radius:13px;
          box-shadow:0 8px 25px #8B5CF644; font-size:23px;
        }
        .brand-name { color:var(--white); font:800 18px Inter,'Segoe UI',sans-serif; letter-spacing:-.04em; }
        .brand-caption { color:#67E8F9; font-size:10px; font-weight:700; letter-spacing:.13em; margin-top:3px; }
        .side-label,.eyebrow,.result-label {
          color:var(--cyan); font-size:10px; font-weight:700; letter-spacing:.14em;
        }
        .side-label { margin:2px 8px 12px; }
        .side-item {
          display:flex; gap:11px; align-items:center; color:var(--body);
          background:#151F35; border:1px solid #334155; border-radius:9px;
          padding:11px 12px; margin:7px 3px; font-size:12px; font-weight:600;
        }
        .side-item span { color:var(--violet); font-size:10px; font-weight:800; }
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
          gap:5px;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
          min-height:40px; padding:8px 10px; border:1px solid transparent;
          border-radius:9px; color:var(--body)!important; background:transparent;
          font-size:12px; font-weight:600;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"] {
          position:absolute; width:1px; height:1px; opacity:0; overflow:hidden;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
          color:#fff!important; background:#242142; border-color:#6D5AC5;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:focus-within {
          outline:2px solid var(--cyan); outline-offset:2px;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
          background:#172238; border-color:#334155;
        }
        .demo-mode-badge {
          display:flex; align-items:center; gap:8px; margin:9px 5px 16px;
          color:#BAE6FD; font-size:10px; font-weight:800; letter-spacing:.08em;
        }
        .sidebar-model {
          margin:28px 4px 14px; padding:14px; border:1px solid #334155;
          border-radius:12px; background:#151F35;
        }
        .sidebar-model.database-status { margin-top:10px; }
        .model-status { display:flex; align-items:center; gap:8px; color:var(--secondary); font-size:10px; font-weight:700; letter-spacing:.09em; }
        .model-name { color:var(--white); font-size:14px; font-weight:700; margin-top:10px; }
        .model-foot { color:var(--secondary); font-size:11px; margin-top:3px; }
        .status-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
        .status-dot.online { background:var(--green); box-shadow:0 0 10px #4ADE8080; }
        .status-dot.offline { background:var(--amber); box-shadow:0 0 10px #FBBF2460; }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:var(--secondary)!important; font-size:11px; }
        .hero {
          position:relative; overflow:hidden; padding:32px 38px; margin:0 0 23px;
          border:1px solid #465575; border-radius:19px;
          background:radial-gradient(ellipse at 87% 45%,#8B5CF633,transparent 35%),
                     linear-gradient(115deg,#151F35,#11192C 75%);
          box-shadow:0 18px 50px #02061740;
        }
        .hero-kicker { color:#67E8F9; font-size:10px; font-weight:800; letter-spacing:.16em; }
        .hero h1 { font-size:clamp(30px,4vw,43px); margin:14px 0 8px; }
        .hero-copy { color:var(--secondary)!important; font-size:15px; max-width:680px; }
        .app-topbar {
          display:flex; align-items:center; justify-content:space-between; gap:18px;
          padding:12px 0 18px; margin:0 0 16px; border-bottom:1px solid #334155;
        }
        .topbar-title { margin-top:4px; color:#fff; font-size:17px; font-weight:700; }
        .topbar-status { display:flex; flex-wrap:wrap; gap:8px; justify-content:flex-end; }
        .status-chip {
          display:inline-flex; align-items:center; gap:7px; padding:7px 10px;
          border:1px solid var(--line); border-radius:20px; font-size:10px;
          font-weight:800; letter-spacing:.04em; white-space:nowrap;
        }
        .status-online { color:#D1FAE5; background:#123022; border-color:#266642; }
        .status-offline { color:#FEF3C7; background:#342812; border-color:#A87520; }
        .dashboard-title { margin:10px 0 12px; font-size:clamp(30px,3.8vw,43px)!important; }
        .dashboard-copy { max-width:700px; color:var(--secondary); font-size:15px; line-height:1.7; }
        .dashboard-illustration,.about-illustration {
          display:block; width:100%; max-height:285px; object-fit:cover;
          border:1px solid #465575; border-radius:16px; box-shadow:0 14px 36px #02061755;
        }
        .status-card {
          min-height:105px; padding:15px 16px; border:1px solid var(--line);
          border-radius:12px; background:#151F35;
        }
        .status-card-success { border-left:3px solid var(--green); }
        .status-card-warning { border-left:3px solid var(--amber); }
        .status-card-error { border-left:3px solid var(--coral); }
        .status-card-info { border-left:3px solid var(--cyan); }
        .status-card-label { color:var(--secondary); font-size:10px; font-weight:800; letter-spacing:.1em; }
        .status-card-value { margin:8px 0 4px; color:#fff; font-size:17px; font-weight:700; }
        .status-card-detail { color:var(--secondary); font-size:11px; line-height:1.5; }
        .workspace-card {
          min-height:150px; padding:18px; border:1px solid var(--line);
          border-radius:14px; background:linear-gradient(145deg,#151F35,#121B2F);
        }
        .workspace-card-number { color:var(--cyan); font-size:10px; font-weight:800; letter-spacing:.12em; }
        .workspace-card h3 { margin:12px 0 8px; font-size:17px!important; }
        .workspace-card p { margin:0; color:var(--secondary); font-size:12px; line-height:1.6; }
        .clarity-principle {
          margin:24px 0; padding:20px 22px; border:1px solid #51457B;
          border-radius:14px; background:linear-gradient(110deg,#1B2340,#151F35);
        }
        .clarity-principle p { margin:9px 0 5px; color:#fff; font-size:20px; font-weight:700; }
        .clarity-principle span { color:var(--secondary); font-size:12px; line-height:1.6; }
        .clarity-stage {
          display:flex; align-items:center; gap:10px; min-height:58px;
          margin:6px 0; padding:10px; border:1px solid var(--line);
          border-radius:10px; background:#111A2D;
        }
        .clarity-stage span {
          display:grid; place-items:center; flex:0 0 26px; height:26px;
          border-radius:8px; color:#D8CCFF; background:#29234B;
          font-size:10px; font-weight:800;
        }
        .clarity-stage b { color:var(--body); font-size:11px; }
        .about-card {
          padding:22px; border:1px solid var(--line); border-radius:14px;
          background:#151F35;
        }
        .about-card h3 { margin:12px 0; font-size:23px!important; }
        .about-card p { color:var(--secondary); font-size:13px; line-height:1.7; }
        .workspace-title { font-size:27px!important; margin:7px 0; }
        .workspace-copy { color:var(--secondary)!important; font-size:14px; margin:0 0 21px; }
        .stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--line); }
        .stTabs [data-baseweb="tab"] {
          color:var(--secondary); background:#111A2D; border:1px solid transparent;
          border-radius:10px 10px 0 0; padding:10px 15px; font-weight:600;
        }
        .stTabs [aria-selected="true"] {
          color:#fff!important; background:#29234B!important; border-color:#8B5CF6!important;
        }
        .stButton > button,.stFormSubmitButton > button {
          min-height:42px; color:var(--body); background:var(--raised);
          border:1px solid #52617A; border-radius:10px; font-weight:700;
          transition:transform .16s,border-color .16s,background .16s;
        }
        .stButton > button:hover,.stFormSubmitButton > button:hover {
          color:#fff; background:#243653; border-color:#A78BFA; transform:translateY(-1px);
        }
        .stButton > button[kind="primary"],.stFormSubmitButton > button[kind="primary"] {
          color:#fff; background:linear-gradient(110deg,#8B5CF6,#4F46E5);
          border-color:#A78BFA; box-shadow:0 6px 20px #7C3AED44;
        }
        .stButton > button[kind="primary"]:hover,.stFormSubmitButton > button[kind="primary"]:hover {
          color:#fff; background:linear-gradient(110deg,#9B6AFF,#5C55F4);
        }
        .stButton > button:focus-visible,.stFormSubmitButton > button:focus-visible,
        input:focus-visible,textarea:focus-visible,[role="radio"]:focus-visible {
          outline:3px solid var(--cyan)!important; outline-offset:3px!important;
        }
        [data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input {
          color:#fff!important; background:#111A2D; border-color:#52617A; font-size:14px;
        }
        textarea::placeholder,input::placeholder { color:var(--secondary)!important; opacity:1; }
        .metric-card {
          background:var(--card); border:1px solid var(--line); border-radius:14px;
          padding:18px; min-height:112px; box-shadow:0 8px 22px #02061730;
        }
        .metric-card.accent-cyan { border-top:3px solid var(--cyan); }
        .metric-card.accent-coral { border-top:3px solid var(--coral); }
        .metric-card.accent-amber { border-top:3px solid var(--amber); }
        .metric-card.accent-green { border-top:3px solid var(--green); }
        .metric-label { color:var(--secondary); font-size:12px; font-weight:600; }
        .metric-value { color:var(--white); font:800 29px Inter,'Segoe UI',sans-serif; margin-top:8px; }
        .metric-caption { color:var(--secondary); font-size:11px; margin-top:2px; }
        .metric-card.accent-violet { border-top:3px solid var(--violet); }
        .metric-card.accent-coral { border-top:3px solid var(--coral); }
        .dashboard-metric { margin:8px 0; }
        .result-label { margin:24px 0 10px; color:var(--violet); }
        .inventory-table-wrap { width:100%; overflow-x:auto; border:1px solid var(--line); border-radius:12px; }
        .inventory-table { width:100%; min-width:900px; border-collapse:collapse; background:#111A2D; }
        .inventory-table th {
          padding:12px 13px; color:#BAE6FD; background:#19263D; text-align:left;
          font-size:10px; letter-spacing:.04em; white-space:nowrap;
          border-bottom:1px solid var(--line);
        }
        .inventory-table td {
          padding:12px 13px; color:var(--body); font-size:11px;
          border-bottom:1px solid #29364B; white-space:nowrap;
        }
        .inventory-table tr:last-child td { border-bottom:0; }
        .inventory-status { display:inline-block; padding:4px 8px; border-radius:14px; font-size:10px; font-weight:700; }
        .inventory-status.shortage { color:#FFE4E8; background:#351B29; border:1px solid #A7425B; }
        .inventory-status.reorder { color:#FEF3C7; background:#342812; border:1px solid #A87520; }
        .inventory-status.healthy { color:#D1FAE5; background:#123022; border:1px solid #266642; }
        .inventory-chart { overflow-x:auto; }
        .inventory-chart svg { display:block; width:100%; min-width:440px; height:auto; }
        .chart-legend { display:flex; gap:18px; margin:0 0 12px 8px; color:var(--secondary); font-size:11px; }
        .chart-legend span { display:inline-flex; align-items:center; gap:7px; }
        .chart-legend i { width:9px; height:9px; border-radius:3px; display:inline-block; }
        .legend-available { background:var(--cyan); }
        .legend-demand { background:var(--violet); }
        .chart-product { fill:#F8FAFC; font-size:12px; font-weight:700; }
        .chart-sku { fill:#CBD5E1; font-size:10px; }
        .chart-track { fill:#1B2942; }
        .chart-available { fill:#38BDF8; }
        .chart-demand { fill:#A78BFA; }
        .chart-value { fill:#FFFFFF; font-size:10px; font-weight:700; }
        .data-table-wrap { width:100%; overflow:auto; border:1px solid var(--line); border-radius:10px; }
        .data-table { width:100%; min-width:680px; border-collapse:collapse; text-align:left; }
        .data-table th { padding:10px 12px; color:#F8FAFC; background:#1B2942; font-size:11px; font-weight:700; }
        .data-table td { padding:9px 12px; color:#E2E8F0; border-top:1px solid #334155; font-size:11px; }
        .data-table tbody tr:hover { background:#1B2942; }
        .synthetic-banner,.ambiguity-banner {
          display:flex; gap:12px; align-items:center; padding:13px 15px;
          border:1px solid #42627C; border-radius:11px; margin:15px 0 20px;
          color:#E0F2FE; background:#12283A; font-size:12px; font-weight:600;
        }
        .ambiguity-banner { align-items:flex-start; border-color:#A87520; color:#FEF3C7; background:#342812; }
        .ambiguity-banner b { color:var(--amber); font-size:14px; }
        .ambiguity-banner p { color:#FEF3C7!important; margin:4px 0 0; font-size:12px; }
        .notice {
          display:flex; align-items:flex-start; gap:10px; padding:12px 14px;
          margin:10px 0; border:1px solid; border-radius:10px;
          font-size:12px; font-weight:600; line-height:1.6;
        }
        .notice-icon {
          display:grid; place-items:center; flex:0 0 22px; height:22px;
          border-radius:50%; font-size:13px; font-weight:800;
        }
        .notice-success { color:#D1FAE5; background:#123022; border-color:#266642; }
        .notice-success .notice-icon { color:#052E16; background:var(--green); }
        .notice-warning { color:#FEF3C7; background:#342812; border-color:#A87520; }
        .notice-warning .notice-icon { color:#1A1307; background:var(--amber); }
        .notice-error { color:#FFE4E8; background:#351B29; border-color:#A7425B; }
        .notice-error .notice-icon { color:#3F0B1C; background:var(--coral); }
        .request-preview,.proposal-action {
          padding:13px 15px; border:1px solid var(--line); border-radius:10px;
          background:#10172A; color:var(--body); line-height:1.7;
        }
        .concept-chip {
          display:inline-block; color:#EDE9FE; background:#29234B;
          border:1px solid #6D5AC5; border-radius:20px; padding:5px 9px;
          margin:5px 5px 0 0; font-size:11px;
        }
        .risk-pill,.approval-pill {
          display:inline-block; padding:7px 9px; margin:4px 0;
          border-radius:20px; white-space:nowrap; font-size:10px; font-weight:800;
        }
        .risk-low { color:#D1FAE5; background:#123022; border:1px solid #266642; }
        .risk-medium { color:#FEF3C7; background:#342812; border:1px solid #A87520; }
        .risk-high { color:#FFE4E8; background:#351B29; border:1px solid #A7425B; }
        .approval-pending { color:#BAE6FD; background:#123149; border:1px solid #25638A; }
        .approval-approved { color:#D1FAE5; background:#123022; border:1px solid #266642; }
        .approval-rejected { color:#FFE4E8; background:#351B29; border:1px solid #A7425B; }
        [data-testid="stAlert"] { color:var(--body); background:var(--card); border:1px solid var(--line); }
        [data-testid="stSpinner"] p { color:var(--cyan)!important; font-weight:600; }
        @media (max-width:900px) {
          .app-topbar { align-items:flex-start; flex-direction:column; }
          .topbar-status { justify-content:flex-start; }
        }
        @media (max-width:850px) {
          [data-testid="stMainBlockContainer"] { padding:1.25rem 1rem 4rem; }
          .hero { padding:25px 22px; }
          .workspace-title { font-size:23px!important; }
        }
        @media (max-width:600px) {
          .hero h1 { font-size:30px; }
          .dashboard-title { font-size:30px!important; }
          .dashboard-illustration,.about-illustration { max-height:210px; }
          .stTabs [data-baseweb="tab"] { padding:8px 9px; font-size:11px; }
          .metric-card { padding:14px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    init_state()
    engine = get_engine()
    store = None
    database_error = ""
    try:
        store = get_inventory_store()
        store.list_inventory()
    except (sqlite3.Error, OSError) as exc:
        LOGGER.exception("Could not verify the local inventory database")
        store = None
        database_error = (
            "The local inventory database could not be opened. "
            "Check local file permissions and application logs."
        )
    except InventoryStoreError as exc:
        store = None
        database_error = str(exc)
    connected, model_names = get_ollama_status()
    inject_styles()
    page = render_sidebar(
        engine,
        connected,
        model_names,
        database_connected=store is not None,
    )
    render_topbar(page, connected, database_connected=store is not None)

    if page == "Dashboard":
        render_dashboard(
            engine,
            store,
            connected,
            model_names,
            database_error,
        )
    elif page == "Knowledge Intelligence":
        render_knowledge_workspace(engine, connected)
    elif page == "Smart Inventory":
        if store:
            render_inventory_workspace(engine, store, connected)
        else:
            render_notice(
                f"Smart Inventory is unavailable because its database could not be opened. {database_error}",
                "error",
            )
    elif page == "Human-Agent Interaction":
        render_human_agent_workspace(engine, connected, store)
    elif page == "Clarity Center":
        render_clarity_center(store)
    elif page == "Activity / Audit":
        render_activity_workspace(store)
    elif page == "Settings & Configuration":
        render_settings_page(engine, connected, model_names, store)
    else:
        render_about()


if __name__ == "__main__":
    main()
