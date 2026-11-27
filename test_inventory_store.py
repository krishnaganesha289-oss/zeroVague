from __future__ import annotations

import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from inventory_store import InventoryStore, InventoryStoreError, StaleProposalError


class InventoryStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.store = InventoryStore(Path(self.temp_dir.name) / "inventory.sqlite3")
        self.today = date.today()
        self.distribution = self.today + timedelta(days=2)
        self.product_id = "KB-204"
        self.store.configure_window(
            self.distribution.isoformat(),
            self.today.isoformat(),
            (self.distribution + timedelta(days=2)).isoformat(),
            "FIFO",
            True,
            "",
            "FIFO",
            "Release only after manager verifies customer status and physical stock.",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def register(self, quantity: int = 6, key: str = "registration-one") -> str:
        row, created = self.store.create_registration(
            customer_id="C-100",
            customer_name="Synthetic Customer",
            product_id=self.product_id,
            quantity=quantity,
            distribution_date=self.distribution.isoformat(),
            urgency="standard",
            partial_allowed=True,
            instruction="Register an exact quantity for the selected date.",
            idempotency_key=key,
        )
        self.assertTrue(created)
        return row["registration_id"]

    def allocate(self, key: str = "allocation-one") -> list[str]:
        proposal = self.store.create_allocation_proposal(
            self.product_id,
            self.distribution.isoformat(),
            "Allocate by the configured FIFO policy.",
            key,
        )
        return self.store.approve_allocation(proposal["proposal_id"])

    def test_registration_submission_is_idempotent(self) -> None:
        first, created = self.store.create_registration(
            "C-100", "Synthetic Customer", self.product_id, 4,
            self.distribution.isoformat(), "standard", True, "Exact request.",
            "duplicate-key",
        )
        duplicate, duplicate_created = self.store.create_registration(
            "C-100", "Synthetic Customer", self.product_id, 4,
            self.distribution.isoformat(), "standard", True, "Exact request.",
            "duplicate-key",
        )
        self.assertTrue(created)
        self.assertFalse(duplicate_created)
        self.assertEqual(first["registration_id"], duplicate["registration_id"])
        self.assertEqual(len(self.store.list_registrations(self.product_id)), 1)

    def test_unallocated_registration_can_be_cancelled_before_deadline(self) -> None:
        registration_id = self.register(7)
        self.store.cancel_registration(registration_id, self.today.isoformat())
        row = self.store.list_registrations(self.product_id)[0]
        self.assertEqual(row["status"], "Cancelled")
        metrics = self.store.inventory_metrics(self.product_id, self.distribution.isoformat())
        self.assertEqual(metrics["registered_demand"], 0)
        self.assertEqual(metrics["physical_stock"], 18)
        self.assertEqual(metrics["reserved_stock"], 0)

    def test_collection_updates_physical_and_reserved_balances_once(self) -> None:
        self.register(6)
        reservation_id = self.allocate()[0]

        self.store.collect_reservation(reservation_id, 3, "collection-once")
        self.store.collect_reservation(reservation_id, 3, "collection-once")
        metrics = self.store.inventory_metrics(self.product_id, self.distribution.isoformat())
        self.assertEqual(metrics["physical_stock"], 15)
        self.assertEqual(metrics["reserved_stock"], 3)
        self.assertEqual(metrics["available_stock"], 12)

        with self.assertRaises(InventoryStoreError):
            self.store.collect_reservation(reservation_id, 4, "collection-too-large")
        after_rejection = self.store.inventory_metrics(self.product_id, self.distribution.isoformat())
        self.assertEqual(after_rejection["physical_stock"], 15)
        self.assertEqual(after_rejection["reserved_stock"], 3)

    def test_recovery_releases_a_reservation_without_adding_physical_stock(self) -> None:
        past_distribution = self.today - timedelta(days=3)
        registration_cutoff = past_distribution - timedelta(days=1)
        collection_deadline = past_distribution + timedelta(days=1)
        self.store.configure_window(
            past_distribution.isoformat(),
            registration_cutoff.isoformat(),
            collection_deadline.isoformat(),
            "FIFO",
            True,
            "",
            "FIFO",
            "Manager verifies customer status, deadline, and physical stock before release.",
        )
        registration, created = self.store.create_registration(
            "C-200", "Expired Customer", self.product_id, 5,
            past_distribution.isoformat(), "standard", True, "Past-dated synthetic request.",
            "past-registration", today=registration_cutoff.isoformat(),
        )
        self.assertTrue(created)
        proposal = self.store.create_allocation_proposal(
            self.product_id, past_distribution.isoformat(), "Allocate the registered demand.",
            "past-allocation",
        )
        reservation_id = self.store.approve_allocation(proposal["proposal_id"])[0]
        as_of = (collection_deadline + timedelta(days=1)).isoformat()
        candidates = self.store.recovery_candidates(as_of)
        self.assertEqual(candidates[0]["reservation_id"], reservation_id)
        recovery = self.store.create_recovery_proposal(
            reservation_id, as_of, True, True,
            "Manager verified customer contact and physical stock.",
            "recovery-proposal",
        )
        released = self.store.approve_recovery(recovery["proposal_id"], as_of)

        metrics = self.store.inventory_metrics(self.product_id, past_distribution.isoformat())
        self.assertEqual(released, 5)
        self.assertEqual(metrics["physical_stock"], 18)
        self.assertEqual(metrics["reserved_stock"], 0)
        self.assertEqual(metrics["available_stock"], 18)
        self.assertEqual(metrics["recovered_stock"], 5)
        with self.assertRaises(InventoryStoreError):
            self.store.approve_recovery(recovery["proposal_id"], as_of)

    def test_recovery_proposal_stales_if_customer_status_changes(self) -> None:
        past_distribution = self.today - timedelta(days=3)
        collection_deadline = past_distribution + timedelta(days=1)
        self.store.configure_window(
            past_distribution.isoformat(),
            (past_distribution - timedelta(days=1)).isoformat(),
            collection_deadline.isoformat(),
            "FIFO",
            True,
            "",
            "FIFO",
            "Verify customer status and physical stock before release.",
        )
        self.store.create_registration(
            "C-300", "Status Check Customer", self.product_id, 4,
            past_distribution.isoformat(), "standard", True, "Past-dated request.",
            "status-registration", today=(past_distribution - timedelta(days=1)).isoformat(),
        )
        allocation = self.store.create_allocation_proposal(
            self.product_id,
            past_distribution.isoformat(),
            "Allocate the registered demand.",
            "status-allocation",
        )
        reservation_id = self.store.approve_allocation(allocation["proposal_id"])[0]
        as_of = (collection_deadline + timedelta(days=1)).isoformat()
        self.store.recovery_candidates(as_of)
        proposal = self.store.create_recovery_proposal(
            reservation_id, as_of, True, True, "Verified before review.", "status-recovery",
        )
        self.store.set_customer_status("C-300", "inactive")

        with self.assertRaises(StaleProposalError):
            self.store.approve_recovery(proposal["proposal_id"], as_of)
        self.assertEqual(
            self.store.inventory_metrics(self.product_id)["reserved_stock"],
            4,
        )

    def test_fifo_priority_and_proportional_allocation_follow_configuration(self) -> None:
        self.store.configure_window(
            self.distribution.isoformat(),
            self.today.isoformat(),
            (self.distribution + timedelta(days=2)).isoformat(),
            "PRIORITY",
            True,
            "Urgent requests are verified first.",
            "FIFO",
            "Review expired reservations after confirming customer status and stock.",
        )
        self.store.create_registration(
            "C-400", "Standard Customer", self.product_id, 12,
            self.distribution.isoformat(), "standard", True, "Standard demand.",
            "priority-standard",
        )
        self.store.create_registration(
            "C-401", "Urgent Customer", self.product_id, 12,
            self.distribution.isoformat(), "urgent", True, "Urgent demand.",
            "priority-urgent",
        )
        priority = self.store.allocation_preview(self.product_id, self.distribution.isoformat())
        self.assertEqual(priority["lines"][0]["customer_id"], "C-401")
        self.assertEqual(priority["lines"][0]["allocate_quantity"], 12)

        proportional_date = self.today + timedelta(days=3)
        self.store.configure_window(
            proportional_date.isoformat(),
            self.today.isoformat(),
            (proportional_date + timedelta(days=2)).isoformat(),
            "PROPORTIONAL",
            True,
            "",
            "FIFO",
            "Review expired reservations after confirming customer status and stock.",
        )
        for customer_id in ("C-402", "C-403"):
            self.store.create_registration(
                customer_id,
                f"Customer {customer_id}",
                self.product_id,
                12,
                proportional_date.isoformat(),
                "standard",
                True,
                "Proportional demand.",
                f"proportional-{customer_id}",
            )
        proportional = self.store.allocation_preview(
            self.product_id,
            proportional_date.isoformat(),
        )
        self.assertEqual(
            [line["allocate_quantity"] for line in proportional["lines"]],
            [9, 9],
        )

    def test_allocated_cancellation_releases_only_after_approval(self) -> None:
        registration_id = self.register(6)
        reservation_id = self.allocate()[0]
        proposal = self.store.create_cancellation_proposal(
            registration_id,
            "Cancel the allocated synthetic request.",
            "cancel-proposal",
        )
        self.assertEqual(
            self.store.inventory_metrics(self.product_id)["reserved_stock"],
            6,
        )
        self.assertEqual(self.store.approve_cancellation(proposal["proposal_id"]), 6)
        self.assertEqual(
            self.store.inventory_metrics(self.product_id)["reserved_stock"],
            0,
        )
        proposals = {
            item["proposal_id"]: item for item in self.store.list_proposals()
        }
        self.assertEqual(proposals[proposal["proposal_id"]]["status"], "approved")

    def test_stale_allocation_proposal_is_closed_without_stock_movement(self) -> None:
        self.register(6)
        first = self.store.create_allocation_proposal(
            self.product_id, self.distribution.isoformat(), "First allocation.", "allocation-first",
        )
        stale = self.store.create_allocation_proposal(
            self.product_id, self.distribution.isoformat(), "Duplicate allocation.", "allocation-stale",
        )
        self.store.approve_allocation(first["proposal_id"])
        with self.assertRaises(StaleProposalError):
            self.store.approve_allocation(stale["proposal_id"])

        self.store.mark_proposal_stale(stale["proposal_id"], "Demand changed after proposal.")
        stored = {
            proposal["proposal_id"]: proposal
            for proposal in self.store.list_proposals()
        }
        self.assertEqual(stored[stale["proposal_id"]]["status"], "stale")
        self.assertEqual(self.store.inventory_metrics(self.product_id)["reserved_stock"], 6)

    def test_reconciliation_cannot_adjust_physical_stock_below_reservations(self) -> None:
        self.register(15)
        self.allocate()
        proposal = self.store.close_day(
            self.product_id,
            self.today.isoformat(),
            10,
            "Count was lower than the active reservation total.",
            "invalid-close",
        )
        self.assertEqual(proposal["status"], "pending")
        with self.assertRaises(InventoryStoreError):
            self.store.approve_daily_close(proposal["proposal_id"])
        metrics = self.store.inventory_metrics(self.product_id)
        self.assertEqual(metrics["physical_stock"], 18)
        self.assertEqual(metrics["reserved_stock"], 15)

    def test_confirmed_incoming_supply_is_not_available_until_received(self) -> None:
        before = self.store.inventory_metrics(self.product_id, self.distribution.isoformat())
        supply_id = self.store.add_incoming_supply(
            self.product_id,
            7,
            (self.today + timedelta(days=1)).isoformat(),
            True,
            "Confirmed synthetic supply",
            "supply-one",
        )
        expected = self.store.inventory_metrics(self.product_id, self.distribution.isoformat())
        self.assertEqual(expected["physical_stock"], before["physical_stock"])
        self.assertEqual(expected["available_stock"], before["available_stock"])
        self.assertEqual(expected["confirmed_incoming"], 7)

        self.store.receive_supply(supply_id, "receipt-one")
        after = self.store.inventory_metrics(self.product_id, self.distribution.isoformat())
        self.assertEqual(after["physical_stock"], before["physical_stock"] + 7)
        self.assertEqual(after["available_stock"], before["available_stock"] + 7)

    def test_discrepant_daily_close_requires_approval_and_records_one_adjustment(self) -> None:
        snapshot = self.store.daily_snapshot(self.product_id, self.today.isoformat())
        proposal = self.store.close_day(
            self.product_id,
            self.today.isoformat(),
            snapshot["calculated_closing"] - 2,
            "Physical count found two fewer units; manager rechecked the count.",
            "close-proposal",
        )
        before_approval = self.store.inventory_metrics(self.product_id)
        self.assertEqual(before_approval["physical_stock"], snapshot["calculated_closing"])

        closed = self.store.approve_daily_close(proposal["proposal_id"])
        after_approval = self.store.inventory_metrics(self.product_id)
        self.assertEqual(after_approval["physical_stock"], snapshot["calculated_closing"] - 2)
        self.assertEqual(closed["next_day_opening"], snapshot["calculated_closing"] - 2)
        self.assertEqual(len(self.store.stock_ledger(self.product_id)), 2)


if __name__ == "__main__":
    unittest.main()
