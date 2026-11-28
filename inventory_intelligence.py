"""Application-level Smart Inventory validation for PS-2 and PS-3.

The ledger remains the source of truth. These checks independently verify
product IDs, quantities, dates, stock balances, and allocation policies
before a manager approves a proposal. Nothing here mutates stock, and
nothing here modifies the original PS-6 engine.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Sequence

from inventory_store import InventoryStore, InventoryStoreError

_SKU_PATTERN = re.compile(r"\b[A-Za-z]{2,4}-[0-9]{3}\b")
_ISO_DATE_PATTERN = re.compile(r"\b(20[0-9]{2}-[0-9]{2}-[0-9]{2})\b")
_QUANTITY_PATTERNS = (
    re.compile(r"\b(?:quantity|qty)\s*(?:of|:|=)?\s*([0-9]{1,6})\b", re.IGNORECASE),
    re.compile(
        r"\b([0-9]{1,6})\s*(?:units?|items?|packs?|cases?|pieces?|pcs?|cartons?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reserve|reserving|allocate|allocating|commit|committing|order|ordering|"
        r"receive|receiving|release|releasing|ship|shipping)\s+([0-9]{1,6})\b",
        re.IGNORECASE,
    ),
)
_INVENTORY_TERMS = re.compile(
    r"\b(?:sku|stock|inventory|allocate|allocation|reserve|reservation|commit|"
    r"commitment|reorder|warehouse|supply|pickup|collection|distribution|"
    r"product\s+id|physical\s+count)\b",
    re.IGNORECASE,
)
_MOVEMENT_TERMS = re.compile(
    r"\b(?:reserve|allocate|commit|release|receive|ship|order)\b",
    re.IGNORECASE,
)
_EXTERNAL_TERMS = re.compile(
    r"\b(?:send|email|contact|purchase\s+order|pay|transfer\s+funds)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InventoryFinding:
    code: str
    severity: str
    message: str
    field: str = ""
    value: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "field": self.field,
            "value": self.value,
        }


@dataclass
class InventoryDecisionPack:
    request: str
    findings: list[InventoryFinding] = field(default_factory=list)
    products: list[dict[str, Any]] = field(default_factory=list)
    windows: list[dict[str, Any]] = field(default_factory=list)
    risk_level: str = "low"
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "request": self.request,
            "findings": [finding.to_dict() for finding in self.findings],
            "products": self.products,
            "windows": self.windows,
            "risk_level": self.risk_level,
            "recommendation": self.recommendation,
        }


@dataclass
class ProposalValidation:
    applicable: bool
    blocking: bool
    risk_level: str
    findings: list[InventoryFinding] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "applicable": self.applicable,
            "blocking": self.blocking,
            "risk_level": self.risk_level,
            "findings": [finding.to_dict() for finding in self.findings],
            "summary": self.summary,
        }


def extract_skus(text: str) -> list[str]:
    """Extract product IDs such as ``KB-204`` in first-seen order."""

    seen: list[str] = []
    for match in _SKU_PATTERN.finditer(text or ""):
        sku = match.group(0).upper()
        if sku not in seen:
            seen.append(sku)
    return seen


def extract_quantities(text: str) -> list[int]:
    """Extract quantities that are explicitly tied to a unit or movement verb."""

    values: list[int] = []
    for pattern in _QUANTITY_PATTERNS:
        for match in pattern.finditer(text or ""):
            quantity = int(match.group(1))
            if quantity > 0 and quantity not in values:
                values.append(quantity)
    return values


def extract_iso_dates(text: str) -> list[str]:
    """Extract valid ISO dates in first-seen order."""

    values: list[str] = []
    for match in _ISO_DATE_PATTERN.finditer(text or ""):
        value = match.group(1)
        try:
            date.fromisoformat(value)
        except ValueError:
            continue
        if value not in values:
            values.append(value)
    return values


def is_inventory_related(text: str) -> bool:
    return bool(_INVENTORY_TERMS.search(text or "") or extract_skus(text))


def _metrics_for(store: InventoryStore, sku: str) -> dict[str, Any] | None:
    try:
        return store.inventory_metrics(sku)
    except (InventoryStoreError, sqlite3.Error, KeyError, ValueError):
        return None


def validate_inventory_request(
    store: InventoryStore,
    request: str,
) -> list[InventoryFinding]:
    """Return deterministic findings for a free-form inventory instruction."""

    findings: list[InventoryFinding] = []
    skus = extract_skus(request)
    quantities = extract_quantities(request)
    dates = extract_iso_dates(request)
    movement = bool(_MOVEMENT_TERMS.search(request or ""))

    if not skus:
        findings.append(
            InventoryFinding(
                code="no_product_reference",
                severity="warning",
                message="No product ID was found. Identify the SKU before acting.",
                field="product_id",
            )
        )

    for sku in skus:
        metrics = _metrics_for(store, sku)
        if metrics is None:
            findings.append(
                InventoryFinding(
                    code="unknown_product",
                    severity="critical",
                    message=f"Product {sku} does not exist in the inventory ledger.",
                    field="product_id",
                    value=sku,
                )
            )
            continue

        available = int(metrics.get("available_stock", 0))
        physical = int(metrics.get("physical_stock", 0))
        for quantity in quantities:
            if quantity > available:
                findings.append(
                    InventoryFinding(
                        code="quantity_exceeds_available",
                        severity="critical",
                        message=(
                            f"{sku}: requested {quantity} units, but only {available} "
                            "are available after reservations."
                        ),
                        field="quantity",
                        value=quantity,
                    )
                )
            elif quantity > physical:
                findings.append(
                    InventoryFinding(
                        code="quantity_exceeds_physical",
                        severity="warning",
                        message=(
                            f"{sku}: requested {quantity} units, but physical stock "
                            f"is {physical}."
                        ),
                        field="quantity",
                        value=quantity,
                    )
                )
        if movement and available <= 0:
            findings.append(
                InventoryFinding(
                    code="no_available_stock",
                    severity="critical",
                    message=(
                        f"{sku}: no net available stock. The movement cannot be "
                        "supported until stock is received or released."
                    ),
                    field="available_stock",
                    value=available,
                )
            )

    for iso_date in dates:
        if date.fromisoformat(iso_date) < date.today():
            findings.append(
                InventoryFinding(
                    code="past_date",
                    severity="warning",
                    message=f"{iso_date} is in the past; confirm the intended date.",
                    field="distribution_date",
                    value=iso_date,
                )
            )
        try:
            window = store.get_window(iso_date)
        except (InventoryStoreError, sqlite3.Error, KeyError, ValueError):
            window = None
        if window is None:
            findings.append(
                InventoryFinding(
                    code="no_window",
                    severity="warning",
                    message=(
                        f"No delivery window is configured for {iso_date}. "
                        "Configure the window before allocating stock."
                    ),
                    field="distribution_date",
                    value=iso_date,
                )
            )
        elif (
            str(window.get("allocation_policy", "")).upper() == "PRIORITY"
            and not str(window.get("priority_definition") or "").strip()
        ):
            findings.append(
                InventoryFinding(
                    code="priority_definition_missing",
                    severity="critical",
                    message=(
                        f"The {iso_date} window uses PRIORITY allocation but has no "
                        "priority definition. Define it before allocating."
                    ),
                    field="priority_definition",
                    value=iso_date,
                )
            )

    return findings


def _risk_from_findings(findings: Sequence[InventoryFinding]) -> str:
    if any(finding.severity == "critical" for finding in findings):
        return "critical"
    if any(finding.severity == "warning" for finding in findings):
        return "warning"
    return "low"


def build_inventory_decision_pack(
    store: InventoryStore,
    request: str,
) -> InventoryDecisionPack:
    """Combine ledger evidence and validation findings into one pack."""

    findings = validate_inventory_request(store, request)
    products: list[dict[str, Any]] = []
    for sku in extract_skus(request):
        metrics = _metrics_for(store, sku)
        if metrics is None:
            products.append({"product_id": sku, "error": "Not found in the ledger."})
        else:
            products.append(dict(metrics))

    windows: list[dict[str, Any]] = []
    for iso_date in extract_iso_dates(request):
        try:
            window = store.get_window(iso_date)
        except (InventoryStoreError, sqlite3.Error, KeyError, ValueError):
            window = None
        windows.append(
            dict(window)
            if window is not None
            else {"distribution_date": iso_date, "error": "No configured window."}
        )

    risk_level = _risk_from_findings(findings)
    if risk_level == "critical":
        recommendation = (
            "Resolve the critical findings before creating or approving a proposal; "
            "the ledger does not support this request as written."
        )
    elif risk_level == "warning":
        recommendation = (
            "Review the warnings and confirm the missing context before acting; "
            "human approval is still required."
        )
    else:
        recommendation = (
            "The request is consistent with the current ledger; human approval is "
            "still required before any stock movement."
        )

    return InventoryDecisionPack(
        request=request,
        findings=findings,
        products=products,
        windows=windows,
        risk_level=risk_level,
        recommendation=recommendation,
    )


def validate_action_proposal(
    proposal: dict[str, Any],
    store: InventoryStore,
    confirmed_intent: str = "",
) -> ProposalValidation:
    """Validate a PS-3 action proposal against confirmed intent and the ledger."""

    steps = proposal.get("proposed_steps") or []
    if not isinstance(steps, list):
        steps = [str(steps)]
    text = "\n".join(
        [
            str(proposal.get("intent_summary") or ""),
            str(proposal.get("proposed_action") or ""),
            *[str(step) for step in steps],
            str(proposal.get("clarified_intent") or ""),
            str(confirmed_intent or ""),
        ]
    )
    if not is_inventory_related(text):
        return ProposalValidation(
            applicable=False,
            blocking=False,
            risk_level="low",
            findings=[],
            summary="No inventory-specific claims were detected in this proposal.",
        )

    findings = validate_inventory_request(store, text)
    if proposal.get("human_review_required") is not True:
        findings.append(
            InventoryFinding(
                code="human_review_missing",
                severity="critical",
                message="The proposal does not require human review.",
                field="human_review_required",
            )
        )
    if _EXTERNAL_TERMS.search(text):
        findings.append(
            InventoryFinding(
                code="demo_only_execution",
                severity="info",
                message=(
                    "This demo records approval only. It does not send messages, "
                    "create purchase orders, or move real stock."
                ),
                field="execution",
            )
        )

    blocking = any(finding.severity == "critical" for finding in findings)
    risk_level = _risk_from_findings(findings)
    if blocking:
        summary = (
            "Critical ledger findings block approval until they are resolved. "
            "PS-6 confirmation is still required and is not replaced by this check."
        )
    elif findings:
        summary = (
            "No blocking ledger finding was detected, but review the warnings before "
            "approval. PS-6 confirmation remains authoritative."
        )
    else:
        summary = (
            "The proposal is consistent with the current ledger. Human approval and "
            "the original PS-6 confirmation are still required."
        )

    return ProposalValidation(
        applicable=True,
        blocking=blocking,
        risk_level=risk_level,
        findings=findings,
        summary=summary,
    )
