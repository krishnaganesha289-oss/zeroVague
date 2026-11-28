"""Tests for the application-level Smart Inventory validation layer (PS-2/PS-3).

These checks run on top of the existing SQLite ledger. They never mutate
stock and never replace PS-6's confirmation workflow.
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from inventory_intelligence import (
    build_inventory_decision_pack,
    extract_iso_dates,
    extract_quantities,
    extract_skus,
    is_inventory_related,
    validate_action_proposal,
    validate_inventory_request,
)
from inventory_store import InventoryStore


class InventoryValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = InventoryStore(Path(self.temp_dir.name) / "inventory.sqlite3")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def configure_priority_window(self) -> str:
        distribution = date.today() + timedelta(days=30)
        self.store.configure_window(
            distribution.isoformat(),
            date.today().isoformat(),
            (distribution + timedelta(days=2)).isoformat(),
            "PRIORITY",
            True,
            "Customers with an active service agreement receive priority.",
            "FIFO",
            "Release only after manager verification.",
        )
        return distribution.isoformat()

    def test_extract_skus_deduplicates(self) -> None:
        self.assertEqual(
            extract_skus("Reserve 12 units of KB-204 and 3 of DK-118, not KB-204."),
            ["KB-204", "DK-118"],
        )

    def test_extract_quantities_requires_a_unit_or_quantity_word(self) -> None:
        self.assertEqual(extract_quantities("reserve 12 units of KB-204"), [12])
        self.assertEqual(extract_quantities("quantity: 4 for DK-118"), [4])
        self.assertEqual(extract_quantities("KB-204 has 204 in its name"), [])

    def test_extract_iso_dates(self) -> None:
        self.assertEqual(
            extract_iso_dates("Allocate KB-204 on 2026-12-01, not 2026-13-40."),
            ["2026-12-01"],
        )

    def test_unknown_product_is_critical(self) -> None:
        findings = validate_inventory_request(self.store, "Reserve 2 units of ZZ-999.")

        self.assertTrue(
            any(f.code == "unknown_product" and f.severity == "critical" for f in findings)
        )

    def test_quantity_above_available_stock_is_critical(self) -> None:
        findings = validate_inventory_request(self.store, "Reserve 50 units of KB-204.")

        self.assertTrue(
            any(
                f.code == "quantity_exceeds_available" and f.severity == "critical"
                for f in findings
            )
        )

    def test_valid_request_has_no_critical_findings(self) -> None:
        findings = validate_inventory_request(self.store, "Reserve 2 units of KB-204.")

        self.assertFalse([f for f in findings if f.severity == "critical"])

    def test_missing_product_reference_is_a_warning(self) -> None:
        findings = validate_inventory_request(self.store, "Reserve 2 units for the next pickup.")

        self.assertTrue(
            any(f.code == "no_product_reference" and f.severity == "warning" for f in findings)
        )

    def test_date_without_a_configured_window_is_a_warning(self) -> None:
        findings = validate_inventory_request(
            self.store,
            "Allocate 2 units of KB-204 on 2026-12-01.",
        )

        self.assertTrue(
            any(f.code == "no_window" and f.severity == "warning" for f in findings)
        )

    def test_priority_window_with_definition_passes(self) -> None:
        distribution = self.configure_priority_window()

        findings = validate_inventory_request(
            self.store,
            f"Allocate 2 units of KB-204 on {distribution}.",
        )

        self.assertFalse([f for f in findings if f.severity == "critical"])

    def test_decision_pack_reports_risk_and_recommendation(self) -> None:
        pack = build_inventory_decision_pack(self.store, "Reserve 50 units of KB-204.")

        self.assertEqual(pack.risk_level, "critical")
        self.assertTrue(pack.findings)
        self.assertIn("KB-204", [row["product_id"] for row in pack.products])
        self.assertIn("resolve", pack.recommendation.lower())

    def test_decision_pack_for_valid_request_is_low_risk(self) -> None:
        pack = build_inventory_decision_pack(self.store, "Reserve 2 units of KB-204.")

        self.assertEqual(pack.risk_level, "low")
        self.assertIn("consistent", pack.recommendation.lower())


class ProposalValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = InventoryStore(Path(self.temp_dir.name) / "inventory.sqlite3")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def proposal(self, action: str, steps: list[str] | None = None) -> dict:
        return {
            "format_version": 3,
            "intent_summary": "Prepare the requested deliverable.",
            "proposed_action": action,
            "proposed_steps": steps or ["Confirm the customer and quantity."],
            "rationale": "The customer requested stock.",
            "expected_outcome": "A reservation is prepared for review.",
            "risk_level": "medium",
            "assumptions": [],
            "risks_or_uncertainties": [],
            "human_approval_scope": "A manager verifies the ledger before approval.",
            "human_review_required": True,
        }

    def test_non_inventory_proposal_is_not_applicable(self) -> None:
        validation = validate_action_proposal(
            self.proposal("Draft a blog post about the launch."),
            self.store,
        )

        self.assertFalse(validation.applicable)
        self.assertFalse(validation.blocking)

    def test_inventory_proposal_within_stock_is_not_blocking(self) -> None:
        validation = validate_action_proposal(
            self.proposal("Reserve 2 units of KB-204 for the customer."),
            self.store,
        )

        self.assertTrue(validation.applicable)
        self.assertFalse(validation.blocking)

    def test_inventory_proposal_above_stock_blocks_approval(self) -> None:
        validation = validate_action_proposal(
            self.proposal("Reserve 50 units of KB-204 for the customer."),
            self.store,
        )

        self.assertTrue(validation.applicable)
        self.assertTrue(validation.blocking)
        self.assertTrue(
            any(f.code == "quantity_exceeds_available" for f in validation.findings)
        )

    def test_unknown_sku_blocks_approval(self) -> None:
        validation = validate_action_proposal(
            self.proposal("Reserve 2 units of ZZ-999."),
            self.store,
        )

        self.assertTrue(validation.blocking)
        self.assertTrue(any(f.code == "unknown_product" for f in validation.findings))

    def test_is_inventory_related(self) -> None:
        self.assertTrue(is_inventory_related("Allocate stock for SKU KB-204."))
        self.assertFalse(is_inventory_related("Write a short poem about autumn."))


if __name__ == "__main__":
    unittest.main()
