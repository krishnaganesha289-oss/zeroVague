from __future__ import annotations

import os
import sqlite3
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

import mentor_demo
from inventory_store import InventoryStore, InventoryStoreError


class CommitmentWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "inventory.sqlite3"
        self.store = InventoryStore(self.database_path)
        self.today = date.today()
        self.distribution = self.today + timedelta(days=2)
        self.product_id = "ST-052"
        self.store.configure_window(
            self.distribution.isoformat(),
            self.today.isoformat(),
            (self.distribution + timedelta(days=2)).isoformat(),
            "FIFO",
            True,
            "",
            "FIFO",
            "Release only after manager verifies the destination and current stock.",
        )
        self.registration, created = self.store.create_registration(
            customer_id="C-100",
            customer_name="Synthetic Customer",
            product_id=self.product_id,
            quantity=4,
            distribution_date=self.distribution.isoformat(),
            urgency="standard",
            partial_allowed=True,
            instruction="Register an exact synthetic demand quantity.",
            idempotency_key="commitment-order-reference",
        )
        self.assertTrue(created)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def add_commitment(
        self,
        *,
        product_id: str | None = None,
        quantity: int = 1,
        description: str = "",
        idempotency_key: str = "commitment-key",
        destination_type: str = "customer",
        destination_reference: str = "C-100",
    ) -> str:
        return self.store.add_other_commitment(
            product_id=product_id or self.product_id,
            quantity=quantity,
            description=description,
            idempotency_key=idempotency_key,
            destination_type=destination_type,
            destination_reference=destination_reference,
        )

    def test_missing_destination_asks_specific_question_without_model_guessing(self) -> None:
        engine = Mock()
        pending_state = SimpleNamespace(inventory_pending=None)
        with (
            patch.object(mentor_demo.st, "session_state", pending_state),
            patch.object(mentor_demo.st, "rerun"),
            patch.object(mentor_demo, "ensure_model_available") as ensure_model,
        ):
            mentor_demo.queue_inventory_action(
                engine,
                connected=False,
                operation="add_commitment",
                instruction="Request 1 unit of Aluminum laptop stand. Destination is not specified.",
                payload={
                    "product_id": self.product_id,
                    "quantity": 1,
                    "description": "",
                    "idempotency_key": "missing-destination",
                    "destination_type": "",
                    "destination_reference": "",
                },
            )

        pending = pending_state.inventory_pending
        self.assertEqual(
            pending["missing_information"],
            ["Commitment destination is not specified."],
        )
        self.assertEqual(
            mentor_demo.commitment_clarification_question(self.store, pending["payload"]),
            "Who or what should receive this Aluminum laptop stand commitment?",
        )
        self.assertEqual(pending["result"]["confusing_words"], [])
        ensure_model.assert_not_called()
        engine.detect_ambiguity.assert_not_called()

    def test_valid_customer_destination_is_accepted(self) -> None:
        commitment_id = self.add_commitment(
            destination_type="customer",
            destination_reference="C-100",
        )
        row = next(
            item
            for item in self.store.list_other_commitments(self.product_id)
            if item["commitment_id"] == commitment_id
        )
        self.assertEqual(row["destination_type"], "customer")
        self.assertEqual(row["destination_reference"], "C-100")
        self.assertEqual(row["destination_label"], "Customer · C-100")

    def test_valid_order_reference_uses_existing_registration_schema(self) -> None:
        commitment_id = self.add_commitment(
            destination_type="order",
            destination_reference=self.registration["registration_id"],
        )
        row = next(
            item
            for item in self.store.list_other_commitments(self.product_id)
            if item["commitment_id"] == commitment_id
        )
        self.assertEqual(row["destination_type"], "order")
        self.assertIn(self.registration["registration_id"], row["destination_label"])
        details = self.store.validate_other_commitment_destination(
            self.product_id,
            "order",
            self.registration["registration_id"],
        )
        self.assertEqual(details["distribution_date"], self.distribution.isoformat())

    def test_valid_reservation_reference_is_accepted(self) -> None:
        proposal = self.store.create_allocation_proposal(
            self.product_id,
            self.distribution.isoformat(),
            "Allocate the registered synthetic demand.",
            "commitment-reservation-allocation",
        )
        reservation_id = self.store.approve_allocation(proposal["proposal_id"])[0]
        commitment_id = self.add_commitment(
            quantity=1,
            idempotency_key="reservation-commitment",
            destination_type="reservation",
            destination_reference=reservation_id,
        )
        row = next(
            item
            for item in self.store.list_other_commitments(self.product_id)
            if item["commitment_id"] == commitment_id
        )
        self.assertEqual(row["destination_reference"], reservation_id)

    def test_invalid_product_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(InventoryStoreError, "Product was not found"):
            self.add_commitment(product_id="INVALID-SKU")

    def test_zero_quantity_is_rejected(self) -> None:
        with self.assertRaisesRegex(InventoryStoreError, "positive whole number"):
            self.add_commitment(quantity=0)

    def test_negative_quantity_is_rejected(self) -> None:
        with self.assertRaisesRegex(InventoryStoreError, "positive whole number"):
            self.add_commitment(quantity=-1)

    def test_quantity_above_net_available_stock_is_rejected(self) -> None:
        available = self.store.inventory_metrics(self.product_id)["available_stock"]
        with self.assertRaisesRegex(InventoryStoreError, "exceeds currently available stock"):
            self.add_commitment(quantity=available + 1)
        self.assertEqual(
            self.store.inventory_metrics(self.product_id)["available_stock"],
            available,
        )

    def test_duplicate_idempotency_key_creates_only_one_commitment(self) -> None:
        first = self.add_commitment(idempotency_key="same-commitment-key")
        duplicate = self.add_commitment(idempotency_key="same-commitment-key")
        self.assertNotEqual(first, "duplicate")
        self.assertEqual(duplicate, "duplicate")
        with self.store._connect() as connection:
            ledger_count = connection.execute(
                "SELECT COUNT(*) FROM stock_ledger WHERE idempotency_key = ?",
                ("same-commitment-key",),
            ).fetchone()[0]
        self.assertEqual(ledger_count, 1)
        self.assertEqual(len(self.store.list_other_commitments(self.product_id)), 1)

    def test_empty_optional_description_is_accepted(self) -> None:
        commitment_id = self.add_commitment(description="")
        row = next(
            item
            for item in self.store.list_other_commitments(self.product_id)
            if item["commitment_id"] == commitment_id
        )
        self.assertEqual(row["description"], "")
        pending = {
            "risk_level": "high",
            "payload": {
                "product_id": self.product_id,
                "quantity": 1,
                "destination_type": "customer",
                "destination_reference": "C-100",
                "description": "",
            },
        }
        summary = mentor_demo.commitment_intent_summary(
            self.store,
            pending,
            pending["payload"],
        )
        self.assertEqual(summary["Description"], "Not provided")

    def test_clarity_items_are_rendered_as_separate_readable_bullets(self) -> None:
        self.assertEqual(
            mentor_demo.format_clarity_items(["commit", "available", "synthetic"]),
            "- commit\n- available\n- synthetic",
        )
        result = mentor_demo.sanitize_commitment_ambiguity(
            {
                "is_ambiguous": True,
                "confusing_words": ["commit", "available", "synthetic"],
                "interpretations": [{"id": "irrelevant"}],
            }
        )
        self.assertFalse(result["is_ambiguous"])
        self.assertEqual(result["confusing_words"], [])
        self.assertEqual(result["interpretations"], [])

    def test_rejected_approval_does_not_change_inventory(self) -> None:
        before = self.store.inventory_metrics(self.product_id)
        pending = {
            "operation": "add_commitment",
            "human_approved": False,
            "payload": {
                "product_id": self.product_id,
                "quantity": 2,
                "description": "",
                "idempotency_key": "rejected-commitment",
                "destination_type": "customer",
                "destination_reference": "C-100",
            },
        }
        with patch.object(mentor_demo, "render_notice") as render_notice:
            mentor_demo.execute_inventory_action(self.store, pending, "Rejected intent")

        after = self.store.inventory_metrics(self.product_id)
        self.assertEqual(after["physical_stock"], before["physical_stock"])
        self.assertEqual(after["reserved_stock"], before["reserved_stock"])
        render_notice.assert_called_once()
        self.assertEqual(self.store.list_other_commitments(self.product_id), [])

    def test_approved_commitment_creates_one_ledger_movement_and_audit_record(self) -> None:
        before = self.store.inventory_metrics(self.product_id)
        pending = {
            "operation": "add_commitment",
            "human_approved": True,
            "payload": {
                "product_id": self.product_id,
                "quantity": 2,
                "description": "",
                "idempotency_key": "approved-commitment",
                "destination_type": "customer",
                "destination_reference": "C-100",
            },
        }
        with patch.object(mentor_demo, "finish_inventory_action") as finish_action:
            mentor_demo.execute_inventory_action(
                self.store,
                pending,
                "Commit 2 Aluminum laptop stands to C-100.",
            )

        after = self.store.inventory_metrics(self.product_id)
        self.assertEqual(after["physical_stock"], before["physical_stock"])
        self.assertEqual(after["reserved_stock"], before["reserved_stock"] + 2)
        rows = self.store.list_other_commitments(self.product_id)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["destination_reference"], "C-100")
        with self.store._connect() as connection:
            ledger_count = connection.execute(
                "SELECT COUNT(*) FROM stock_ledger WHERE idempotency_key = ?",
                ("approved-commitment",),
            ).fetchone()[0]
        audit = [
            item
            for item in self.store.audit_history()
            if item["action"] == "add_other_commitment"
        ]
        self.assertEqual(ledger_count, 1)
        self.assertEqual(len(audit), 1)
        self.assertTrue(finish_action.called)

    def test_ui_requires_destination_review_then_explicit_approval(self) -> None:
        original_database = os.environ.get("ZEROVAGUE_INVENTORY_DB")
        os.environ["ZEROVAGUE_INVENTORY_DB"] = str(self.database_path)
        mentor_demo.st.cache_resource.clear()
        pending = {
            "id": "ui-approval-check",
            "operation": "add_commitment",
            "instruction": (
                "Request 1 unit of Aluminum laptop stand. Destination is not specified."
            ),
            "payload": {
                "product_id": self.product_id,
                "quantity": 1,
                "description": "",
                "idempotency_key": "ui-approval-check",
                "destination_type": "",
                "destination_reference": "",
            },
            "result": {
                "is_ambiguous": True,
                "confusing_words": [],
                "interpretations": [],
                "literal_meaning": "Commitment destination is not specified.",
            },
            "risk_level": "high",
            "risk_reason": "Stock changes require review.",
            "missing_information": ["Commitment destination is not specified."],
            "clarified": False,
        }
        try:
            app = AppTest.from_file(
                str(Path(__file__).with_name("mentor_demo.py")),
                default_timeout=60,
            )
            app.session_state["active_workspace"] = "Smart Inventory"
            app.session_state["inventory_pending"] = pending
            app.run()
            app.selectbox(
                key="commitment_destination_type_ui-approval-check"
            ).set_value("customer")
            app.text_input(
                key="commitment_destination_reference_ui-approval-check"
            ).set_value("C-100")
            next(
                button
                for button in app.form_submit_button
                if button.label == "Confirm destination and review commitment"
            ).click().run()

            clarified = app.session_state["inventory_pending"]
            self.assertTrue(clarified["clarified"])
            self.assertFalse(clarified.get("human_approved", False))
            self.assertEqual(self.store.list_other_commitments(self.product_id), [])

            app.checkbox(key="inventory_commitment_ack_ui-approval-check").check()
            next(
                button
                for button in app.form_submit_button
                if button.label == "Approve and record commitment"
            ).click().run()
            self.assertEqual(len(self.store.list_other_commitments(self.product_id)), 1)
        finally:
            mentor_demo.st.cache_resource.clear()
            if original_database is None:
                os.environ.pop("ZEROVAGUE_INVENTORY_DB", None)
            else:
                os.environ["ZEROVAGUE_INVENTORY_DB"] = original_database

    def test_all_workspace_routes_render_without_errors(self) -> None:
        original_database = os.environ.get("ZEROVAGUE_INVENTORY_DB")
        os.environ["ZEROVAGUE_INVENTORY_DB"] = str(self.database_path)
        mentor_demo.st.cache_resource.clear()
        try:
            app = AppTest.from_file(
                str(Path(__file__).with_name("mentor_demo.py")),
                default_timeout=60,
            )
            app.session_state["active_workspace"] = "Dashboard"
            app.run()
            app.button(key="dashboard_open_02").click().run()
            self.assertEqual(
                app.session_state["active_workspace"],
                "Smart Inventory",
            )
            self.assertFalse(app.exception)
            routes = (
                "Dashboard",
                "Knowledge Intelligence",
                "Smart Inventory",
                "Human-Agent Interaction",
                "Clarity Center",
                "Activity / Audit",
                "Settings & Configuration",
                "About zeroVague",
            )
            for route in routes:
                with self.subTest(route=route):
                    app.session_state["active_workspace"] = route
                    app.run()
                    self.assertFalse(
                        app.exception,
                        msg=f"{route} rendered with Streamlit exceptions: {app.exception}",
                    )
        finally:
            mentor_demo.st.cache_resource.clear()
            if original_database is None:
                os.environ.pop("ZEROVAGUE_INVENTORY_DB", None)
            else:
                os.environ["ZEROVAGUE_INVENTORY_DB"] = original_database

    def test_existing_commitment_rows_survive_additive_schema_migration(self) -> None:
        legacy_path = Path(self.temp_dir.name) / "legacy.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.execute(
                """
                CREATE TABLE other_commitments (
                    commitment_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    released_quantity INTEGER NOT NULL DEFAULT 0,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO other_commitments
                    (commitment_id, product_id, quantity, description, created_at)
                VALUES ('COM-LEGACY', 'ST-052', 2, '', '2025-01-01T00:00:00+00:00')
                """
            )
            connection.commit()
        finally:
            connection.close()

        migrated = InventoryStore(legacy_path)
        with migrated._connect() as connection:
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(other_commitments)")
            }
            row = connection.execute(
                "SELECT commitment_id, destination_type, destination_reference "
                "FROM other_commitments WHERE commitment_id = 'COM-LEGACY'"
            ).fetchone()
        self.assertIn("destination_type", columns)
        self.assertIn("destination_reference", columns)
        self.assertEqual(row["commitment_id"], "COM-LEGACY")
        self.assertEqual(row["destination_type"], "")
        self.assertEqual(row["destination_reference"], "")


if __name__ == "__main__":
    unittest.main()
