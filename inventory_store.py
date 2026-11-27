"""SQLite-backed synthetic inventory workflows for the mentor demonstration."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator


ALLOCATION_POLICIES = ("FIFO", "PRIORITY", "PROPORTIONAL")
PRIORITY_LEVELS = {"standard": 0, "priority": 1, "urgent": 2}

DEMO_PRODUCTS = (
    ("KB-204", "Wireless keyboard", "Peripherals", 18, 4.0, 5),
    ("DK-118", "USB-C docking station", "Connectivity", 7, 2.0, 9),
    ("WC-330", "HD webcam", "Video", 28, 1.5, 7),
    ("ST-052", "Aluminum laptop stand", "Ergonomics", 12, 1.0, 4),
    ("CB-009", "HDMI cable · 2 m", "Connectivity", 5, 3.0, 6),
    ("HB-415", "Seven-port USB hub", "Connectivity", 32, 2.0, 4),
    ("HS-071", "Noise-isolating headset", "Audio", 14, 2.0, 5),
)


class InventoryStoreError(Exception):
    """Expected inventory validation or state error."""


class StaleProposalError(InventoryStoreError):
    """A pending proposal no longer matches current inventory state."""


class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


class InventoryStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else Path(__file__).with_name("mentor_inventory.sqlite3")
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path,
            timeout=10,
            isolation_level=None,
            factory=_ClosingConnection,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _date(value: str) -> date:
        try:
            return date.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise InventoryStoreError("Enter a valid date in YYYY-MM-DD format.") from exc

    @staticmethod
    def _positive_integer(value: Any, label: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise InventoryStoreError(f"{label} must be a positive whole number.")
        return value

    @staticmethod
    def _audit(
        connection: sqlite3.Connection,
        action: str,
        entity_id: str,
        details: dict[str, Any],
    ) -> None:
        connection.execute(
            "INSERT INTO audit_log (audit_id, action, entity_id, details_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (uuid.uuid4().hex, action, entity_id, json.dumps(details), InventoryStore._now()),
        )

    @staticmethod
    def _ledger(
        connection: sqlite3.Connection,
        product_id: str,
        movement_type: str,
        physical_delta: int,
        reserved_delta: int,
        reference_type: str,
        reference_id: str,
        idempotency_key: str,
        effective_date: str | None = None,
        note: str = "",
    ) -> None:
        if physical_delta == 0 and reserved_delta == 0:
            raise InventoryStoreError("A stock-ledger movement must change a balance.")
        connection.execute(
            """
            INSERT INTO stock_ledger (
                movement_id, product_id, movement_type, physical_delta, reserved_delta,
                reference_type, reference_id, idempotency_key, effective_date, created_at, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uuid.uuid4().hex,
                product_id,
                movement_type,
                physical_delta,
                reserved_delta,
                reference_type,
                reference_id,
                idempotency_key,
                effective_date or date.today().isoformat(),
                InventoryStore._now(),
                note,
            ),
        )

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS products (
                    product_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    daily_demand REAL NOT NULL CHECK (daily_demand >= 0),
                    lead_time_days INTEGER NOT NULL CHECK (lead_time_days >= 0),
                    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
                );
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK (status IN ('active', 'inactive')),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS delivery_windows (
                    distribution_date TEXT PRIMARY KEY,
                    registration_deadline TEXT NOT NULL,
                    collection_deadline TEXT NOT NULL,
                    allocation_policy TEXT NOT NULL
                        CHECK (allocation_policy IN ('FIFO', 'PRIORITY', 'PROPORTIONAL')),
                    allow_partial INTEGER NOT NULL CHECK (allow_partial IN (0, 1)),
                    priority_definition TEXT NOT NULL DEFAULT '',
                    tie_breaker TEXT NOT NULL DEFAULT 'FIFO',
                    recovery_policy TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS registrations (
                    registration_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    requested_quantity INTEGER NOT NULL CHECK (requested_quantity > 0),
                    distribution_date TEXT NOT NULL,
                    urgency TEXT NOT NULL DEFAULT 'standard'
                        CHECK (urgency IN ('standard', 'priority', 'urgent')),
                    partial_allowed INTEGER NOT NULL CHECK (partial_allowed IN (0, 1)),
                    status TEXT NOT NULL
                        CHECK (status IN ('Registered', 'Allocated', 'Waiting list', 'Cancelled')),
                    instruction TEXT NOT NULL DEFAULT '',
                    registered_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_registrations_demand
                    ON registrations(product_id, distribution_date, status, registered_at);
                CREATE TABLE IF NOT EXISTS reservations (
                    reservation_id TEXT PRIMARY KEY,
                    registration_id TEXT NOT NULL REFERENCES registrations(registration_id),
                    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    distribution_date TEXT NOT NULL,
                    collection_deadline TEXT NOT NULL,
                    allocated_quantity INTEGER NOT NULL CHECK (allocated_quantity > 0),
                    collected_quantity INTEGER NOT NULL DEFAULT 0
                        CHECK (collected_quantity >= 0 AND collected_quantity <= allocated_quantity),
                    released_quantity INTEGER NOT NULL DEFAULT 0
                        CHECK (released_quantity >= 0 AND collected_quantity + released_quantity <= allocated_quantity),
                    status TEXT NOT NULL
                        CHECK (status IN ('Allocated', 'Partially collected', 'Collected', 'Cancelled', 'Expired')),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reservations_product
                    ON reservations(product_id, distribution_date, status);
                CREATE TABLE IF NOT EXISTS reservation_events (
                    event_id TEXT PRIMARY KEY,
                    reservation_id TEXT NOT NULL REFERENCES reservations(reservation_id),
                    event_type TEXT NOT NULL,
                    quantity INTEGER NOT NULL CHECK (quantity >= 0),
                    details TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS waiting_list (
                    waiting_id TEXT PRIMARY KEY,
                    registration_id TEXT NOT NULL UNIQUE REFERENCES registrations(registration_id),
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
                    requested_quantity INTEGER NOT NULL CHECK (requested_quantity > 0),
                    fulfilled_quantity INTEGER NOT NULL DEFAULT 0 CHECK (fulfilled_quantity >= 0),
                    priority TEXT NOT NULL DEFAULT 'standard'
                        CHECK (priority IN ('standard', 'priority', 'urgent')),
                    status TEXT NOT NULL CHECK (status IN ('waiting', 'offered', 'fulfilled', 'cancelled')),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_waiting_queue
                    ON waiting_list(product_id, status, priority, created_at);
                CREATE TABLE IF NOT EXISTS incoming_supply (
                    supply_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    expected_date TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK (status IN ('unconfirmed', 'confirmed', 'received', 'cancelled')),
                    note TEXT NOT NULL DEFAULT '',
                    idempotency_key TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS other_commitments (
                    commitment_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    released_quantity INTEGER NOT NULL DEFAULT 0 CHECK (released_quantity >= 0 AND released_quantity <= quantity),
                    description TEXT NOT NULL DEFAULT '',
                    destination_type TEXT NOT NULL DEFAULT '',
                    destination_reference TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS proposals (
                    proposal_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    operation_type TEXT NOT NULL
                        CHECK (operation_type IN ('allocation', 'recovery', 'cancellation', 'daily_close', 'adjustment')),
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    distribution_date TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'stale')),
                    request TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    risk_level TEXT NOT NULL CHECK (risk_level IN ('low', 'medium', 'high')),
                    risk_reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_pending_proposals
                    ON proposals(status, operation_type, created_at);
                CREATE TABLE IF NOT EXISTS stock_ledger (
                    movement_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    movement_type TEXT NOT NULL,
                    physical_delta INTEGER NOT NULL,
                    reserved_delta INTEGER NOT NULL,
                    reference_type TEXT NOT NULL,
                    reference_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    effective_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    CHECK (physical_delta != 0 OR reserved_delta != 0)
                );
                CREATE INDEX IF NOT EXISTS idx_ledger_product_date
                    ON stock_ledger(product_id, effective_date, created_at);
                CREATE TABLE IF NOT EXISTS daily_closings (
                    close_date TEXT NOT NULL,
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    opening_stock INTEGER NOT NULL CHECK (opening_stock >= 0),
                    confirmed_receipts INTEGER NOT NULL CHECK (confirmed_receipts >= 0),
                    allocated_quantity INTEGER NOT NULL CHECK (allocated_quantity >= 0),
                    collected_quantity INTEGER NOT NULL CHECK (collected_quantity >= 0),
                    released_quantity INTEGER NOT NULL CHECK (released_quantity >= 0),
                    adjustment_quantity INTEGER NOT NULL,
                    calculated_closing INTEGER NOT NULL CHECK (calculated_closing >= 0),
                    verified_closing INTEGER NOT NULL CHECK (verified_closing >= 0),
                    next_day_opening INTEGER NOT NULL CHECK (next_day_opening >= 0),
                    reconciled INTEGER NOT NULL CHECK (reconciled IN (0, 1)),
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (close_date, product_id)
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    audit_id TEXT PRIMARY KEY,
                    action TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
        finally:
            connection.close()

        with self._transaction() as connection:
            commitment_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(other_commitments)")
            }
            for column in ("destination_type", "destination_reference"):
                if column not in commitment_columns:
                    connection.execute(
                        f"ALTER TABLE other_commitments "
                        f"ADD COLUMN {column} TEXT NOT NULL DEFAULT ''"
                    )

        with self._transaction() as connection:
            for product in DEMO_PRODUCTS:
                product_id, name, category, opening, demand, lead_time = product
                connection.execute(
                    """
                    INSERT OR IGNORE INTO products
                        (product_id, name, category, daily_demand, lead_time_days)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (product_id, name, category, demand, lead_time),
                )
                existing = connection.execute(
                    "SELECT 1 FROM stock_ledger WHERE idempotency_key = ?",
                    (f"seed-opening:{product_id}",),
                ).fetchone()
                if not existing:
                    self._ledger(
                        connection,
                        product_id,
                        "opening",
                        opening,
                        0,
                        "seed",
                        product_id,
                        f"seed-opening:{product_id}",
                        "2000-01-01",
                        "Synthetic mentor-demo opening balance",
                    )

    def list_products(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT product_id, name, category, daily_demand, lead_time_days "
                "FROM products WHERE active = 1 ORDER BY name"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_window(self, distribution_date: str) -> dict[str, Any] | None:
        self._date(distribution_date)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM delivery_windows WHERE distribution_date = ?",
                (distribution_date,),
            ).fetchone()
        return dict(row) if row else None

    def list_windows(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM delivery_windows ORDER BY distribution_date DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def configure_window(
        self,
        distribution_date: str,
        registration_deadline: str,
        collection_deadline: str,
        allocation_policy: str,
        allow_partial: bool,
        priority_definition: str,
        tie_breaker: str,
        recovery_policy: str,
    ) -> None:
        distribution = self._date(distribution_date)
        registration_cutoff = self._date(registration_deadline)
        collection_cutoff = self._date(collection_deadline)
        policy = allocation_policy.upper().strip()
        if policy not in ALLOCATION_POLICIES:
            raise InventoryStoreError("Select an allocation policy explicitly.")
        if registration_cutoff > distribution:
            raise InventoryStoreError("Registration deadline cannot be after distribution.")
        if collection_cutoff < distribution:
            raise InventoryStoreError("Collection deadline cannot be before distribution.")
        if not recovery_policy.strip():
            raise InventoryStoreError("Configure a recovery policy before saving this window.")
        if policy == "PRIORITY":
            if not priority_definition.strip():
                raise InventoryStoreError("Define what qualifies as priority or urgent.")
            if tie_breaker != "FIFO":
                raise InventoryStoreError("Priority ties must use the configured FIFO tie-breaker.")
        if policy == "PROPORTIONAL" and not allow_partial:
            raise InventoryStoreError("Proportional allocation requires partial fulfilment.")
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT 1 FROM registrations WHERE distribution_date = ? "
                "AND status != 'Cancelled' LIMIT 1",
                (distribution_date,),
            ).fetchone()
            if existing:
                prior = connection.execute(
                    "SELECT allocation_policy, allow_partial FROM delivery_windows "
                    "WHERE distribution_date = ?",
                    (distribution_date,),
                ).fetchone()
                if prior and (
                    prior["allocation_policy"] != policy
                    or bool(prior["allow_partial"]) != allow_partial
                ):
                    raise InventoryStoreError(
                        "Allocation policy is locked after demand is registered. "
                        "Create a new distribution window instead."
                    )
            connection.execute(
                """
                INSERT INTO delivery_windows (
                    distribution_date, registration_deadline, collection_deadline,
                    allocation_policy, allow_partial, priority_definition, tie_breaker,
                    recovery_policy, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(distribution_date) DO UPDATE SET
                    registration_deadline = excluded.registration_deadline,
                    collection_deadline = excluded.collection_deadline,
                    allocation_policy = excluded.allocation_policy,
                    allow_partial = excluded.allow_partial,
                    priority_definition = excluded.priority_definition,
                    tie_breaker = excluded.tie_breaker,
                    recovery_policy = excluded.recovery_policy,
                    updated_at = excluded.updated_at
                """,
                (
                    distribution_date,
                    registration_deadline,
                    collection_deadline,
                    policy,
                    int(allow_partial),
                    priority_definition.strip(),
                    tie_breaker,
                    recovery_policy.strip(),
                    self._now(),
                ),
            )
            self._audit(
                connection,
                "configure_delivery_window",
                distribution_date,
                {
                    "registration_deadline": registration_deadline,
                    "collection_deadline": collection_deadline,
                    "allocation_policy": policy,
                    "allow_partial": allow_partial,
                    "recovery_policy": recovery_policy.strip(),
                },
            )

    def create_registration(
        self,
        customer_id: str,
        customer_name: str,
        product_id: str,
        quantity: int,
        distribution_date: str,
        urgency: str,
        partial_allowed: bool,
        instruction: str,
        idempotency_key: str,
        today: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        quantity = self._positive_integer(quantity, "Quantity")
        customer_id = customer_id.strip()
        customer_name = customer_name.strip()
        urgency = urgency.lower().strip()
        if not customer_id or not customer_name:
            raise InventoryStoreError("Customer ID and customer name are required.")
        if not idempotency_key.strip():
            raise InventoryStoreError("A submission key is required to prevent duplicates.")
        today_value = self._date(today or date.today().isoformat())
        distribution = self._date(distribution_date)
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM registrations WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing:
                return dict(existing), False
            product = connection.execute(
                "SELECT 1 FROM products WHERE product_id = ? AND active = 1",
                (product_id,),
            ).fetchone()
            if not product:
                raise InventoryStoreError("Selected product does not exist or is inactive.")
            window = connection.execute(
                "SELECT * FROM delivery_windows WHERE distribution_date = ?",
                (distribution_date,),
            ).fetchone()
            if not window:
                raise InventoryStoreError("A manager-configured delivery window is required.")
            deadline = self._date(window["registration_deadline"])
            if today_value > deadline:
                raise InventoryStoreError("The registration deadline has passed.")
            if distribution < today_value:
                raise InventoryStoreError("Distribution date must be today or later.")
            if urgency not in PRIORITY_LEVELS:
                raise InventoryStoreError("Select a valid urgency level.")
            if window["allocation_policy"] != "PRIORITY" and urgency != "standard":
                raise InventoryStoreError(
                    "Urgency choices are available only under a manager-configured priority policy."
                )
            if partial_allowed and not window["allow_partial"]:
                raise InventoryStoreError("Partial fulfilment is not permitted for this distribution.")
            if window["allocation_policy"] == "PROPORTIONAL" and not partial_allowed:
                raise InventoryStoreError(
                    "This distribution uses proportional allocation; partial fulfilment must be accepted."
                )

            now = self._now()
            connection.execute(
                """
                INSERT INTO customers (customer_id, display_name, status, created_at)
                VALUES (?, ?, 'active', ?)
                ON CONFLICT(customer_id) DO UPDATE SET display_name = excluded.display_name
                """,
                (customer_id, customer_name, now),
            )
            registration_id = "REG-" + uuid.uuid4().hex[:12].upper()
            connection.execute(
                """
                INSERT INTO registrations (
                    registration_id, idempotency_key, customer_id, product_id,
                    requested_quantity, distribution_date, urgency, partial_allowed,
                    status, instruction, registered_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Registered', ?, ?, ?)
                """,
                (
                    registration_id,
                    idempotency_key,
                    customer_id,
                    product_id,
                    quantity,
                    distribution_date,
                    urgency,
                    int(partial_allowed),
                    instruction.strip(),
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO waiting_list (
                    waiting_id, registration_id, product_id, customer_id,
                    requested_quantity, fulfilled_quantity, priority, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, 'waiting', ?)
                """,
                (
                    "WAIT-" + uuid.uuid4().hex[:12].upper(),
                    registration_id,
                    product_id,
                    customer_id,
                    quantity,
                    urgency,
                    now,
                ),
            )
            self._audit(
                connection,
                "register_demand",
                registration_id,
                {
                    "customer_id": customer_id,
                    "product_id": product_id,
                    "quantity": quantity,
                    "distribution_date": distribution_date,
                },
            )
            row = connection.execute(
                "SELECT * FROM registrations WHERE registration_id = ?",
                (registration_id,),
            ).fetchone()
            return dict(row), True

    def list_registrations(
        self,
        product_id: str | None = None,
        distribution_date: str | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT r.*, c.display_name, p.name AS product_name,
                   COALESCE(a.allocated_quantity, 0) AS allocated_quantity,
                   COALESCE(a.collected_quantity, 0) AS collected_quantity,
                   MAX(0, r.requested_quantity - COALESCE(a.net_allocated, 0)) AS unallocated_quantity
            FROM registrations r
            JOIN customers c ON c.customer_id = r.customer_id
            JOIN products p ON p.product_id = r.product_id
            LEFT JOIN (
                SELECT registration_id,
                       SUM(allocated_quantity) AS allocated_quantity,
                       SUM(collected_quantity) AS collected_quantity,
                       SUM(allocated_quantity - released_quantity) AS net_allocated
                FROM reservations GROUP BY registration_id
            ) a ON a.registration_id = r.registration_id
            WHERE 1 = 1
        """
        params: list[Any] = []
        if product_id:
            query += " AND r.product_id = ?"
            params.append(product_id)
        if distribution_date:
            query += " AND r.distribution_date = ?"
            params.append(distribution_date)
        query += " ORDER BY r.registered_at, r.registration_id"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def modify_registration(
        self,
        registration_id: str,
        quantity: int,
        distribution_date: str,
        urgency: str,
        partial_allowed: bool,
        today: str | None = None,
    ) -> None:
        quantity = self._positive_integer(quantity, "Quantity")
        self._date(distribution_date)
        today_value = self._date(today or date.today().isoformat())
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM registrations WHERE registration_id = ?",
                (registration_id,),
            ).fetchone()
            if not row:
                raise InventoryStoreError("Registration was not found.")
            if row["status"] == "Cancelled":
                raise InventoryStoreError("Cancelled registrations cannot be modified.")
            if today_value > self._date(
                connection.execute(
                    "SELECT registration_deadline FROM delivery_windows WHERE distribution_date = ?",
                    (row["distribution_date"],),
                ).fetchone()[0]
            ):
                raise InventoryStoreError("The registration deadline has passed.")
            existing_allocations = connection.execute(
                "SELECT 1 FROM reservations WHERE registration_id = ? LIMIT 1",
                (registration_id,),
            ).fetchone()
            if existing_allocations:
                raise InventoryStoreError(
                    "Allocated registrations need a manager-reviewed cancellation and re-registration."
                )
            window = connection.execute(
                "SELECT * FROM delivery_windows WHERE distribution_date = ?",
                (distribution_date,),
            ).fetchone()
            if not window or today_value > self._date(window["registration_deadline"]):
                raise InventoryStoreError("The new distribution window is not accepting registrations.")
            urgency = urgency.lower().strip()
            if urgency not in PRIORITY_LEVELS:
                raise InventoryStoreError("Select a valid urgency level.")
            if window["allocation_policy"] != "PRIORITY" and urgency != "standard":
                raise InventoryStoreError("Urgency is not enabled for this allocation policy.")
            if partial_allowed and not window["allow_partial"]:
                raise InventoryStoreError("Partial fulfilment is not permitted for this distribution.")
            connection.execute(
                """
                UPDATE registrations SET requested_quantity = ?, distribution_date = ?,
                    urgency = ?, partial_allowed = ?, status = 'Registered', updated_at = ?
                WHERE registration_id = ?
                """,
                (
                    quantity,
                    distribution_date,
                    urgency,
                    int(partial_allowed),
                    self._now(),
                    registration_id,
                ),
            )
            connection.execute(
                "UPDATE waiting_list SET requested_quantity = ?, priority = ?, status = 'waiting' "
                "WHERE registration_id = ?",
                (quantity, urgency, registration_id),
            )
            self._audit(
                connection,
                "modify_registration",
                registration_id,
                {"quantity": quantity, "distribution_date": distribution_date},
            )

    def cancel_registration(self, registration_id: str, today: str | None = None) -> None:
        today_value = self._date(today or date.today().isoformat())
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM registrations WHERE registration_id = ?",
                (registration_id,),
            ).fetchone()
            if not row:
                raise InventoryStoreError("Registration was not found.")
            if row["status"] == "Cancelled":
                raise InventoryStoreError("Registration is already cancelled.")
            if connection.execute(
                "SELECT 1 FROM reservations WHERE registration_id = ? LIMIT 1",
                (registration_id,),
            ).fetchone():
                raise InventoryStoreError(
                    "This registration has allocations. Use the manager-approved cancellation workflow."
                )
            window = connection.execute(
                "SELECT registration_deadline FROM delivery_windows WHERE distribution_date = ?",
                (row["distribution_date"],),
            ).fetchone()
            if not window or today_value > self._date(window["registration_deadline"]):
                raise InventoryStoreError("This registration is no longer eligible for self-service cancellation.")
            connection.execute(
                "UPDATE registrations SET status = 'Cancelled', updated_at = ? WHERE registration_id = ?",
                (self._now(), registration_id),
            )
            connection.execute(
                "UPDATE waiting_list SET status = 'cancelled' WHERE registration_id = ?",
                (registration_id,),
            )
            self._audit(connection, "cancel_registration", registration_id, {})

    def create_cancellation_proposal(
        self,
        registration_id: str,
        request: str,
        idempotency_key: str,
        today: str | None = None,
    ) -> dict[str, Any]:
        today_value = self._date(today or date.today().isoformat())
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM proposals WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing:
                return dict(existing)
            registration = connection.execute(
                "SELECT * FROM registrations WHERE registration_id = ?",
                (registration_id,),
            ).fetchone()
            if not registration or registration["status"] == "Cancelled":
                raise InventoryStoreError("Registration is missing or already cancelled.")
            window = connection.execute(
                "SELECT registration_deadline FROM delivery_windows WHERE distribution_date = ?",
                (registration["distribution_date"],),
            ).fetchone()
            if not window or today_value > self._date(window["registration_deadline"]):
                raise InventoryStoreError("The registration is no longer eligible for cancellation.")
            reservation_rows = connection.execute(
                """
                SELECT reservation_id, allocated_quantity, collected_quantity, released_quantity
                FROM reservations WHERE registration_id = ?
                """,
                (registration_id,),
            ).fetchall()
            reservations = [
                {
                    "reservation_id": row["reservation_id"],
                    "quantity": row["allocated_quantity"]
                    - row["collected_quantity"]
                    - row["released_quantity"],
                }
                for row in reservation_rows
                if row["allocated_quantity"] - row["collected_quantity"] - row["released_quantity"] > 0
            ]
            if not reservations:
                raise InventoryStoreError(
                    "This registration has no active allocation; use eligible self-service cancellation."
                )
            proposal_id = "CANCEL-" + uuid.uuid4().hex[:12].upper()
            connection.execute(
                """
                INSERT INTO proposals (
                    proposal_id, idempotency_key, operation_type, product_id,
                    distribution_date, status, request, payload_json, risk_level,
                    risk_reason, created_at
                ) VALUES (?, ?, 'cancellation', ?, ?, 'pending', ?, ?, 'high', ?, ?)
                """,
                (
                    proposal_id,
                    idempotency_key,
                    registration["product_id"],
                    registration["distribution_date"],
                    request.strip(),
                    json.dumps({"registration_id": registration_id, "reservations": reservations}),
                    "Cancellation releases active reservations and may affect waiting customers.",
                    self._now(),
                ),
            )
            self._audit(
                connection,
                "propose_registration_cancellation",
                proposal_id,
                {"registration_id": registration_id, "reservations": reservations},
            )
            return dict(connection.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
            ).fetchone())

    def approve_cancellation(self, proposal_id: str) -> int:
        released_total = 0
        with self._transaction() as connection:
            proposal = connection.execute(
                "SELECT * FROM proposals WHERE proposal_id = ? AND operation_type = 'cancellation'",
                (proposal_id,),
            ).fetchone()
            if not proposal or proposal["status"] != "pending":
                raise InventoryStoreError("Cancellation proposal is missing or no longer pending.")
            payload = json.loads(proposal["payload_json"])
            now = self._now()
            for item in payload["reservations"]:
                reservation = connection.execute(
                    "SELECT * FROM reservations WHERE reservation_id = ?",
                    (item["reservation_id"],),
                ).fetchone()
                if not reservation:
                    raise StaleProposalError("A reservation no longer exists.")
                remaining = (
                    reservation["allocated_quantity"]
                    - reservation["collected_quantity"]
                    - reservation["released_quantity"]
                )
                if remaining != item["quantity"]:
                    raise StaleProposalError("Reservation quantity changed; review cancellation again.")
                self._ledger(
                    connection,
                    reservation["product_id"],
                    "release",
                    0,
                    -remaining,
                    "reservation",
                    reservation["reservation_id"],
                    f"cancellation:{proposal_id}:{reservation['reservation_id']}",
                    note="Manager-approved cancellation release",
                )
                connection.execute(
                    "UPDATE reservations SET released_quantity = released_quantity + ?, status = 'Cancelled' "
                    "WHERE reservation_id = ?",
                    (remaining, reservation["reservation_id"]),
                )
                connection.execute(
                    """
                    INSERT INTO reservation_events
                        (event_id, reservation_id, event_type, quantity, details, created_at)
                    VALUES (?, ?, 'cancelled', ?, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex,
                        reservation["reservation_id"],
                        remaining,
                        proposal_id,
                        now,
                    ),
                )
                released_total += remaining
            connection.execute(
                "UPDATE registrations SET status = 'Cancelled', updated_at = ? WHERE registration_id = ?",
                (now, payload["registration_id"]),
            )
            connection.execute(
                "UPDATE waiting_list SET status = 'cancelled' WHERE registration_id = ?",
                (payload["registration_id"],),
            )
            connection.execute(
                "UPDATE proposals SET status = 'approved', decided_at = ? WHERE proposal_id = ?",
                (now, proposal_id),
            )
            self._audit(
                connection,
                "approve_registration_cancellation",
                proposal_id,
                {
                    "registration_id": payload["registration_id"],
                    "released_quantity": released_total,
                },
            )
        return released_total

    def set_customer_status(self, customer_id: str, status: str) -> None:
        status = status.lower().strip()
        if status not in {"active", "inactive"}:
            raise InventoryStoreError("Customer status must be active or inactive.")
        with self._transaction() as connection:
            cursor = connection.execute(
                "UPDATE customers SET status = ? WHERE customer_id = ?",
                (status, customer_id),
            )
            if cursor.rowcount == 0:
                raise InventoryStoreError("Customer was not found.")
            self._audit(connection, "set_customer_status", customer_id, {"status": status})

    def list_customers(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT customer_id, display_name, status, created_at "
                "FROM customers ORDER BY display_name, customer_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def _metrics(
        self,
        connection: sqlite3.Connection,
        product_id: str,
        distribution_date: str | None = None,
    ) -> dict[str, Any]:
        product = connection.execute(
            "SELECT * FROM products WHERE product_id = ? AND active = 1",
            (product_id,),
        ).fetchone()
        if not product:
            raise InventoryStoreError("Product was not found or is inactive.")
        physical = connection.execute(
            "SELECT COALESCE(SUM(physical_delta), 0) AS total FROM stock_ledger WHERE product_id = ?",
            (product_id,),
        ).fetchone()["total"]
        reserved = connection.execute(
            "SELECT COALESCE(SUM(reserved_delta), 0) AS total FROM stock_ledger WHERE product_id = ?",
            (product_id,),
        ).fetchone()["total"]
        if physical < 0:
            raise InventoryStoreError("Ledger invariant failed: physical stock cannot be negative.")
        if reserved < 0:
            raise InventoryStoreError("Ledger invariant failed: commitments cannot be negative.")

        params: list[Any] = [product_id]
        date_filter = ""
        if distribution_date:
            self._date(distribution_date)
            date_filter = " AND distribution_date = ?"
            params.append(distribution_date)
        demand = connection.execute(
            "SELECT COALESCE(SUM(requested_quantity), 0) AS total FROM registrations "
            "WHERE product_id = ? AND status != 'Cancelled'" + date_filter,
            params,
        ).fetchone()["total"]
        allocation_params: list[Any] = [product_id]
        allocation_filter = ""
        if distribution_date:
            allocation_filter = " AND distribution_date = ?"
            allocation_params.append(distribution_date)
        allocation = connection.execute(
            """
            SELECT COALESCE(SUM(allocated_quantity - released_quantity), 0) AS net_allocated,
                   COALESCE(SUM(collected_quantity), 0) AS collected
            FROM reservations WHERE product_id = ?
            """ + allocation_filter,
            allocation_params,
        ).fetchone()
        unallocated = max(0, demand - allocation["net_allocated"])
        available = max(0, physical - reserved)
        collected = connection.execute(
            "SELECT COALESCE(SUM(-physical_delta), 0) AS total FROM stock_ledger "
            "WHERE product_id = ? AND movement_type = 'collection'",
            (product_id,),
        ).fetchone()["total"]
        recovered = connection.execute(
            "SELECT COALESCE(SUM(-reserved_delta), 0) AS total FROM stock_ledger "
            "WHERE product_id = ? AND movement_type = 'release'",
            (product_id,),
        ).fetchone()["total"]
        supply_params: list[Any] = [
            product_id,
            "confirmed",
            date.today().isoformat(),
        ]
        supply_filter = " AND expected_date >= ?"
        if distribution_date:
            supply_filter += " AND expected_date <= ?"
            supply_params.append(distribution_date)
        confirmed_incoming = connection.execute(
            "SELECT COALESCE(SUM(quantity), 0) AS total FROM incoming_supply "
            "WHERE product_id = ? AND status = ?" + supply_filter,
            supply_params,
        ).fetchone()["total"]
        days_cover = (
            round(available / product["daily_demand"], 1)
            if product["daily_demand"] > 0
            else None
        )
        shortage = max(0, unallocated - available)
        future_shortage = max(0, unallocated - available - confirmed_incoming)
        return {
            "product_id": product_id,
            "product_name": product["name"],
            "physical_stock": physical,
            "available_stock": available,
            "reserved_stock": reserved,
            "allocated_to_date": allocation["net_allocated"],
            "collected_stock": collected,
            "recovered_stock": recovered,
            "registered_demand": demand,
            "unallocated_demand": unallocated,
            "waiting_list_demand": unallocated,
            "shortage_quantity": shortage,
            "days_of_cover": days_cover,
            "confirmed_incoming": confirmed_incoming,
            "potential_future_shortage": future_shortage,
            "daily_demand": product["daily_demand"],
            "lead_time_days": product["lead_time_days"],
            "commitment_conflict": reserved > physical,
        }

    def inventory_metrics(
        self,
        product_id: str,
        distribution_date: str | None = None,
    ) -> dict[str, Any]:
        with self._connect() as connection:
            return self._metrics(connection, product_id, distribution_date)

    def list_inventory(self, distribution_date: str | None = None) -> list[dict[str, Any]]:
        return [
            self.inventory_metrics(product["product_id"], distribution_date)
            for product in self.list_products()
        ]

    def allocation_preview(
        self,
        product_id: str,
        distribution_date: str,
    ) -> dict[str, Any]:
        with self._connect() as connection:
            window_row = connection.execute(
                "SELECT * FROM delivery_windows WHERE distribution_date = ?",
                (distribution_date,),
            ).fetchone()
            if not window_row:
                raise InventoryStoreError("Configure this distribution window before allocating.")
            window = dict(window_row)
            metrics = self._metrics(connection, product_id, distribution_date)
            rows = connection.execute(
                """
                SELECT r.*, c.display_name,
                       COALESCE(a.net_allocated, 0) AS net_allocated
                FROM registrations r
                JOIN customers c ON c.customer_id = r.customer_id
                LEFT JOIN (
                    SELECT registration_id,
                           SUM(allocated_quantity - released_quantity) AS net_allocated
                    FROM reservations GROUP BY registration_id
                ) a ON a.registration_id = r.registration_id
                WHERE r.product_id = ? AND r.distribution_date = ?
                  AND r.status != 'Cancelled'
                ORDER BY r.registered_at, r.registration_id
                """,
                (product_id, distribution_date),
            ).fetchall()

        demands = []
        for row in rows:
            data = dict(row)
            remaining = max(0, data["requested_quantity"] - data["net_allocated"])
            if remaining:
                data["remaining_demand"] = remaining
                demands.append(data)
        if window["allocation_policy"] == "PRIORITY":
            demands.sort(
                key=lambda item: (
                    -PRIORITY_LEVELS[item["urgency"]],
                    item["registered_at"],
                    item["registration_id"],
                )
            )
        available = metrics["available_stock"]
        allocations = {item["registration_id"]: 0 for item in demands}
        reasons: dict[str, str] = {}
        if window["allocation_policy"] == "PROPORTIONAL":
            total_demand = sum(item["remaining_demand"] for item in demands)
            if total_demand and available:
                for item in demands:
                    share = min(
                        item["remaining_demand"],
                        math.floor(available * item["remaining_demand"] / total_demand),
                    )
                    allocations[item["registration_id"]] = share
                remaining_units = available - sum(allocations.values())
                for item in demands:
                    if remaining_units <= 0:
                        break
                    key = item["registration_id"]
                    if allocations[key] < item["remaining_demand"]:
                        allocations[key] += 1
                        remaining_units -= 1
                for item in demands:
                    reasons[item["registration_id"]] = "Proportional share; ties resolved by registration time."
        else:
            remaining_units = available
            for item in demands:
                needed = item["remaining_demand"]
                can_partial = bool(window["allow_partial"]) and bool(item["partial_allowed"])
                if needed <= remaining_units:
                    allocations[item["registration_id"]] = needed
                    remaining_units -= needed
                    reasons[item["registration_id"]] = (
                        "Full request fits available stock under FIFO order."
                        if window["allocation_policy"] == "FIFO"
                        else "Priority level followed by registration time."
                    )
                elif can_partial and remaining_units:
                    allocations[item["registration_id"]] = remaining_units
                    reasons[item["registration_id"]] = "Partial fulfilment allowed by manager and customer."
                    remaining_units = 0
                else:
                    reasons[item["registration_id"]] = (
                        "Insufficient stock for a full allocation; request remains on the waiting list."
                    )

        lines = []
        waiting_position = 0
        for item in demands:
            allocated = allocations[item["registration_id"]]
            unfulfilled = item["remaining_demand"] - allocated
            if unfulfilled:
                waiting_position += 1
            lines.append({
                "registration_id": item["registration_id"],
                "customer_id": item["customer_id"],
                "customer_name": item["display_name"],
                "requested_remaining": item["remaining_demand"],
                "allocate_quantity": allocated,
                "unfulfilled_quantity": unfulfilled,
                "waiting_position": waiting_position if unfulfilled else None,
                "urgency": item["urgency"],
                "reason": reasons.get(item["registration_id"], "Allocation policy applied."),
            })
        return {
            "product_id": product_id,
            "distribution_date": distribution_date,
            "policy": window["allocation_policy"],
            "allow_partial": bool(window["allow_partial"]),
            "available_at_preview": available,
            "lines": lines,
            "total_allocated": sum(item["allocate_quantity"] for item in lines),
            "total_waiting": sum(item["unfulfilled_quantity"] for item in lines),
            "risk_level": "high" if metrics["shortage_quantity"] else "medium",
            "risk_reason": (
                "Demand exceeds uncommitted physical stock."
                if metrics["shortage_quantity"]
                else "Allocations reserve stock and require manager review."
            ),
        }

    def create_allocation_proposal(
        self,
        product_id: str,
        distribution_date: str,
        request: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        preview = self.allocation_preview(product_id, distribution_date)
        if preview["total_allocated"] <= 0:
            raise InventoryStoreError("There is no available stock to allocate.")
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM proposals WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing:
                return dict(existing)
            proposal_id = "ALLOC-" + uuid.uuid4().hex[:12].upper()
            payload = {
                "lines": preview["lines"],
                "available_at_preview": preview["available_at_preview"],
                "policy": preview["policy"],
            }
            connection.execute(
                """
                INSERT INTO proposals (
                    proposal_id, idempotency_key, operation_type, product_id,
                    distribution_date, status, request, payload_json, risk_level,
                    risk_reason, created_at
                ) VALUES (?, ?, 'allocation', ?, ?, 'pending', ?, ?, ?, ?, ?)
                """,
                (
                    proposal_id,
                    idempotency_key,
                    product_id,
                    distribution_date,
                    request.strip(),
                    json.dumps(payload),
                    preview["risk_level"],
                    preview["risk_reason"],
                    self._now(),
                ),
            )
            self._audit(
                connection,
                "propose_allocation",
                proposal_id,
                {
                    "product_id": product_id,
                    "distribution_date": distribution_date,
                    "total_allocated": preview["total_allocated"],
                },
            )
            return dict(connection.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
            ).fetchone())

    def list_proposals(self, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM proposals"
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY created_at DESC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        result = []
        for row in rows:
            data = dict(row)
            data["payload"] = json.loads(data.pop("payload_json"))
            result.append(data)
        return result

    def approve_allocation(self, proposal_id: str) -> list[str]:
        reservation_ids = []
        with self._transaction() as connection:
            proposal = connection.execute(
                "SELECT * FROM proposals WHERE proposal_id = ? AND operation_type = 'allocation'",
                (proposal_id,),
            ).fetchone()
            if not proposal or proposal["status"] != "pending":
                raise InventoryStoreError("Allocation proposal is missing or no longer pending.")
            payload = json.loads(proposal["payload_json"])
            available_now = self._metrics(
                connection, proposal["product_id"], proposal["distribution_date"]
            )["available_stock"]
            planned = sum(
                line["allocate_quantity"] for line in payload["lines"]
            )
            if planned > available_now:
                raise StaleProposalError(
                    "Available stock changed after this proposal. Recalculate before approval."
                )

            now = self._now()
            for line in payload["lines"]:
                quantity = line["allocate_quantity"]
                if quantity <= 0:
                    continue
                registration = connection.execute(
                    """
                    SELECT r.*, w.collection_deadline
                    FROM registrations r JOIN delivery_windows w
                      ON w.distribution_date = r.distribution_date
                    WHERE r.registration_id = ? AND r.status != 'Cancelled'
                    """,
                    (line["registration_id"],),
                ).fetchone()
                if not registration:
                    raise StaleProposalError("A registration in this proposal is no longer eligible.")
                allocated = connection.execute(
                    "SELECT COALESCE(SUM(allocated_quantity - released_quantity), 0) AS total "
                    "FROM reservations WHERE registration_id = ?",
                    (line["registration_id"],),
                ).fetchone()["total"]
                demand_remaining = registration["requested_quantity"] - allocated
                if quantity > demand_remaining:
                    raise StaleProposalError("A registration changed after the proposal was prepared.")
                reservation_id = "RSV-" + uuid.uuid4().hex[:12].upper()
                connection.execute(
                    """
                    INSERT INTO reservations (
                        reservation_id, registration_id, customer_id, product_id,
                        distribution_date, collection_deadline, allocated_quantity,
                        status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Allocated', ?)
                    """,
                    (
                        reservation_id,
                        registration["registration_id"],
                        registration["customer_id"],
                        registration["product_id"],
                        registration["distribution_date"],
                        registration["collection_deadline"],
                        quantity,
                        now,
                    ),
                )
                self._ledger(
                    connection,
                    registration["product_id"],
                    "allocation",
                    0,
                    quantity,
                    "reservation",
                    reservation_id,
                    f"allocation:{proposal_id}:{registration['registration_id']}",
                    registration["distribution_date"],
                    "Manager-approved reservation",
                )
                connection.execute(
                    """
                    INSERT INTO reservation_events
                        (event_id, reservation_id, event_type, quantity, details, created_at)
                    VALUES (?, ?, 'allocated', ?, ?, ?)
                    """,
                    (uuid.uuid4().hex, reservation_id, quantity, proposal_id, now),
                )
                allocated_after = allocated + quantity
                new_remaining = max(0, registration["requested_quantity"] - allocated_after)
                new_status = "Allocated" if new_remaining == 0 else "Waiting list"
                connection.execute(
                    "UPDATE registrations SET status = ?, updated_at = ? WHERE registration_id = ?",
                    (new_status, now, registration["registration_id"]),
                )
                connection.execute(
                    "UPDATE waiting_list SET fulfilled_quantity = ?, status = ? "
                    "WHERE registration_id = ?",
                    (
                        allocated_after,
                        "fulfilled" if new_remaining == 0 else "waiting",
                        registration["registration_id"],
                    ),
                )
                reservation_ids.append(reservation_id)

            connection.execute(
                "UPDATE proposals SET status = 'approved', decided_at = ? WHERE proposal_id = ?",
                (now, proposal_id),
            )
            self._audit(
                connection,
                "approve_allocation",
                proposal_id,
                {"reservations": reservation_ids},
            )
        return reservation_ids

    def reject_proposal(self, proposal_id: str, reason: str) -> None:
        if not reason.strip():
            raise InventoryStoreError("Provide a reason before rejecting a proposal.")
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status FROM proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            if not row or row["status"] != "pending":
                raise InventoryStoreError("Proposal is missing or no longer pending.")
            connection.execute(
                "UPDATE proposals SET status = 'rejected', decided_at = ? WHERE proposal_id = ?",
                (self._now(), proposal_id),
            )
            self._audit(connection, "reject_proposal", proposal_id, {"reason": reason.strip()})

    def mark_proposal_stale(self, proposal_id: str, reason: str) -> None:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status FROM proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            if not row or row["status"] != "pending":
                raise InventoryStoreError("Proposal is missing or no longer pending.")
            connection.execute(
                "UPDATE proposals SET status = 'stale', decided_at = ? WHERE proposal_id = ?",
                (self._now(), proposal_id),
            )
            self._audit(
                connection,
                "mark_proposal_stale",
                proposal_id,
                {"reason": reason.strip()},
            )

    def list_reservations(
        self,
        product_id: str | None = None,
        distribution_date: str | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT v.*, c.display_name, p.name AS product_name,
                   (v.allocated_quantity - v.collected_quantity - v.released_quantity)
                       AS remaining_reserved_quantity
            FROM reservations v
            JOIN customers c ON c.customer_id = v.customer_id
            JOIN products p ON p.product_id = v.product_id
            WHERE 1 = 1
        """
        params: list[Any] = []
        if product_id:
            query += " AND v.product_id = ?"
            params.append(product_id)
        if distribution_date:
            query += " AND v.distribution_date = ?"
            params.append(distribution_date)
        query += " ORDER BY v.created_at DESC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def collect_reservation(
        self,
        reservation_id: str,
        quantity: int,
        idempotency_key: str,
    ) -> None:
        quantity = self._positive_integer(quantity, "Collection quantity")
        with self._transaction() as connection:
            if connection.execute(
                "SELECT 1 FROM stock_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone():
                return
            reservation = connection.execute(
                "SELECT * FROM reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if not reservation or reservation["status"] in {"Cancelled", "Expired", "Collected"}:
                raise InventoryStoreError("Reservation is not available for collection.")
            remaining = (
                reservation["allocated_quantity"]
                - reservation["collected_quantity"]
                - reservation["released_quantity"]
            )
            if quantity > remaining:
                raise InventoryStoreError(
                    f"Collection exceeds the remaining allocated quantity ({remaining})."
                )
            metrics = self._metrics(connection, reservation["product_id"])
            if quantity > metrics["physical_stock"] or quantity > metrics["reserved_stock"]:
                raise InventoryStoreError("Physical stock or reserved stock is insufficient.")
            self._ledger(
                connection,
                reservation["product_id"],
                "collection",
                -quantity,
                -quantity,
                "reservation",
                reservation_id,
                idempotency_key,
                date.today().isoformat(),
                "Manager-simulated collection",
            )
            collected = reservation["collected_quantity"] + quantity
            status = (
                "Collected"
                if collected + reservation["released_quantity"] == reservation["allocated_quantity"]
                else "Partially collected"
            )
            connection.execute(
                "UPDATE reservations SET collected_quantity = ?, status = ? WHERE reservation_id = ?",
                (collected, status, reservation_id),
            )
            connection.execute(
                """
                INSERT INTO reservation_events
                    (event_id, reservation_id, event_type, quantity, details, created_at)
                VALUES (?, ?, 'collected', ?, 'Manager-simulated collection', ?)
                """,
                (uuid.uuid4().hex, reservation_id, quantity, self._now()),
            )
            self._audit(
                connection,
                "collect_reservation",
                reservation_id,
                {"quantity": quantity},
            )

    def reservation_history(self, reservation_id: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT e.*, v.registration_id, v.customer_id, p.name AS product_name
            FROM reservation_events e
            JOIN reservations v ON v.reservation_id = e.reservation_id
            JOIN products p ON p.product_id = v.product_id
        """
        params: tuple[Any, ...] = ()
        if reservation_id:
            query += " WHERE e.reservation_id = ?"
            params = (reservation_id,)
        query += " ORDER BY e.created_at DESC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def add_incoming_supply(
        self,
        product_id: str,
        quantity: int,
        expected_date: str,
        confirmed: bool,
        note: str,
        idempotency_key: str,
    ) -> str:
        quantity = self._positive_integer(quantity, "Incoming quantity")
        self._date(expected_date)
        with self._transaction() as connection:
            if connection.execute(
                "SELECT 1 FROM incoming_supply WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone():
                return "duplicate"
            if not connection.execute(
                "SELECT 1 FROM products WHERE product_id = ? AND active = 1",
                (product_id,),
            ).fetchone():
                raise InventoryStoreError("Product was not found or is inactive.")
            supply_id = "SUP-" + uuid.uuid4().hex[:12].upper()
            connection.execute(
                """
                INSERT INTO incoming_supply
                    (supply_id, product_id, quantity, expected_date, status, note,
                     idempotency_key, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    supply_id,
                    product_id,
                    quantity,
                    expected_date,
                    "confirmed" if confirmed else "unconfirmed",
                    note.strip(),
                    idempotency_key,
                    self._now(),
                ),
            )
            self._audit(
                connection,
                "record_incoming_supply",
                supply_id,
                {"quantity": quantity, "confirmed": confirmed, "expected_date": expected_date},
            )
            return supply_id

    def list_incoming_supply(self, product_id: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT s.*, p.name AS product_name
            FROM incoming_supply s JOIN products p ON p.product_id = s.product_id
        """
        params: tuple[Any, ...] = ()
        if product_id:
            query += " WHERE s.product_id = ?"
            params = (product_id,)
        query += " ORDER BY expected_date"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def confirm_incoming_supply(self, supply_id: str) -> None:
        with self._transaction() as connection:
            cursor = connection.execute(
                "UPDATE incoming_supply SET status = 'confirmed' "
                "WHERE supply_id = ? AND status = 'unconfirmed'",
                (supply_id,),
            )
            if cursor.rowcount == 0:
                raise InventoryStoreError("Only unconfirmed supply can be confirmed.")
            self._audit(connection, "confirm_incoming_supply", supply_id, {})

    def receive_supply(self, supply_id: str, idempotency_key: str) -> None:
        with self._transaction() as connection:
            if connection.execute(
                "SELECT 1 FROM stock_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone():
                return
            supply = connection.execute(
                "SELECT * FROM incoming_supply WHERE supply_id = ?",
                (supply_id,),
            ).fetchone()
            if not supply or supply["status"] != "confirmed":
                raise InventoryStoreError("Only confirmed, not-yet-received supply can be received.")
            self._ledger(
                connection,
                supply["product_id"],
                "receipt",
                supply["quantity"],
                0,
                "incoming_supply",
                supply_id,
                idempotency_key,
                date.today().isoformat(),
                "Verified physical receipt",
            )
            connection.execute(
                "UPDATE incoming_supply SET status = 'received' WHERE supply_id = ?",
                (supply_id,),
            )
            self._audit(
                connection,
                "receive_supply",
                supply_id,
                {"quantity": supply["quantity"]},
            )

    def _validate_other_commitment_destination(
        self,
        connection: sqlite3.Connection,
        product_id: str,
        destination_type: str,
        destination_reference: str,
    ) -> dict[str, Any]:
        destination_type = (destination_type or "").strip().lower()
        destination_reference = (destination_reference or "").strip()
        if destination_type not in {"customer", "order", "reservation"}:
            raise InventoryStoreError("Choose a customer, order, or reservation destination.")
        if not destination_reference:
            raise InventoryStoreError("A destination reference is required.")

        if destination_type == "customer":
            row = connection.execute(
                """
                SELECT customer_id, display_name
                FROM customers
                WHERE customer_id = ? AND status = 'active'
                """,
                (destination_reference,),
            ).fetchone()
            if not row:
                raise InventoryStoreError("Customer reference was not found or is inactive.")
            return {
                "destination_type": destination_type,
                "destination_reference": destination_reference,
                "destination_label": (
                    f"Customer · {row['display_name']} ({row['customer_id']})"
                ),
                "distribution_date": None,
            }

        if destination_type == "order":
            row = connection.execute(
                """
                SELECT r.registration_id, r.product_id, r.distribution_date,
                       r.status, c.display_name
                FROM registrations r
                JOIN customers c ON c.customer_id = r.customer_id
                WHERE r.registration_id = ? AND r.status != 'Cancelled'
                """,
                (destination_reference,),
            ).fetchone()
            if not row:
                raise InventoryStoreError(
                    "Order reference must match an active registration ID; "
                    "the existing schema has no separate orders table."
                )
            if row["product_id"] != product_id:
                raise InventoryStoreError(
                    "Order reference belongs to a different product."
                )
            return {
                "destination_type": destination_type,
                "destination_reference": destination_reference,
                "destination_label": (
                    f"Order / registration · {row['registration_id']} "
                    f"({row['display_name']})"
                ),
                "distribution_date": row["distribution_date"],
            }

        row = connection.execute(
            """
            SELECT v.reservation_id, v.product_id, v.distribution_date,
                   v.status, v.allocated_quantity, v.collected_quantity,
                   v.released_quantity, c.display_name
            FROM reservations v
            JOIN customers c ON c.customer_id = v.customer_id
            WHERE v.reservation_id = ?
              AND v.status IN ('Allocated', 'Partially collected')
              AND v.allocated_quantity > v.collected_quantity + v.released_quantity
            """,
            (destination_reference,),
        ).fetchone()
        if not row:
            raise InventoryStoreError(
                "Reservation reference was not found or is no longer active."
            )
        if row["product_id"] != product_id:
            raise InventoryStoreError(
                "Reservation reference belongs to a different product."
            )
        return {
            "destination_type": destination_type,
            "destination_reference": destination_reference,
            "destination_label": (
                f"Reservation · {row['reservation_id']} ({row['display_name']})"
            ),
            "distribution_date": row["distribution_date"],
        }

    def validate_other_commitment_destination(
        self,
        product_id: str,
        destination_type: str,
        destination_reference: str,
    ) -> dict[str, Any]:
        with self._connect() as connection:
            return self._validate_other_commitment_destination(
                connection,
                product_id,
                destination_type,
                destination_reference,
            )

    def add_other_commitment(
        self,
        product_id: str,
        quantity: int,
        description: str | None = "",
        idempotency_key: str = "",
        destination_type: str = "",
        destination_reference: str = "",
    ) -> str:
        quantity = self._positive_integer(quantity, "Committed quantity")
        description = (description or "").strip()
        idempotency_key = (idempotency_key or "").strip()
        if not idempotency_key:
            raise InventoryStoreError("An idempotency key is required.")
        with self._transaction() as connection:
            if connection.execute(
                "SELECT 1 FROM stock_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone():
                return "duplicate"
            destination = self._validate_other_commitment_destination(
                connection,
                product_id,
                destination_type,
                destination_reference,
            )
            metrics = self._metrics(connection, product_id)
            if quantity > metrics["available_stock"]:
                raise InventoryStoreError("Other commitment exceeds currently available stock.")
            commitment_id = "COM-" + uuid.uuid4().hex[:12].upper()
            connection.execute(
                """
                INSERT INTO other_commitments
                    (commitment_id, product_id, quantity, description,
                     destination_type, destination_reference, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    commitment_id,
                    product_id,
                    quantity,
                    description,
                    destination["destination_type"],
                    destination["destination_reference"],
                    self._now(),
                ),
            )
            self._ledger(
                connection,
                product_id,
                "other_commitment",
                0,
                quantity,
                "other_commitment",
                commitment_id,
                idempotency_key,
                note=description or destination["destination_label"],
            )
            self._audit(
                connection,
                "add_other_commitment",
                commitment_id,
                {
                    "product_id": product_id,
                    "quantity": quantity,
                    "description": description or None,
                    "destination_type": destination["destination_type"],
                    "destination_reference": destination["destination_reference"],
                    "destination_label": destination["destination_label"],
                },
            )
            return commitment_id

    def release_other_commitment(
        self,
        commitment_id: str,
        quantity: int,
        idempotency_key: str,
    ) -> None:
        quantity = self._positive_integer(quantity, "Release quantity")
        with self._transaction() as connection:
            if connection.execute(
                "SELECT 1 FROM stock_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone():
                return
            row = connection.execute(
                "SELECT * FROM other_commitments WHERE commitment_id = ?",
                (commitment_id,),
            ).fetchone()
            if not row:
                raise InventoryStoreError("Other commitment was not found.")
            remaining = row["quantity"] - row["released_quantity"]
            if quantity > remaining:
                raise InventoryStoreError("Release exceeds the remaining commitment.")
            self._ledger(
                connection,
                row["product_id"],
                "release",
                0,
                -quantity,
                "other_commitment",
                commitment_id,
                idempotency_key,
                note="Manager-approved release of other commitment",
            )
            connection.execute(
                "UPDATE other_commitments SET released_quantity = released_quantity + ? "
                "WHERE commitment_id = ?",
                (quantity, commitment_id),
            )
            self._audit(
                connection,
                "release_other_commitment",
                commitment_id,
                {"quantity": quantity},
            )

    def list_other_commitments(self, product_id: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT c.*, p.name AS product_name,
                   (c.quantity - c.released_quantity) AS remaining_quantity
            FROM other_commitments c JOIN products p ON p.product_id = c.product_id
            WHERE c.quantity > c.released_quantity
        """
        params: tuple[Any, ...] = ()
        if product_id:
            query += " AND c.product_id = ?"
            params = (product_id,)
        query += " ORDER BY c.created_at DESC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        commitments = [dict(row) for row in rows]
        for commitment in commitments:
            if commitment["destination_reference"]:
                commitment["destination_label"] = (
                    f"{commitment['destination_type'].title()} · "
                    f"{commitment['destination_reference']}"
                )
            else:
                commitment["destination_label"] = "Not provided"
        return commitments

    def refresh_expired_reservations(self, as_of_date: str) -> int:
        self._date(as_of_date)
        with self._transaction() as connection:
            rows = connection.execute(
                """
                SELECT reservation_id, allocated_quantity, collected_quantity, released_quantity
                FROM reservations WHERE collection_deadline < ?
                  AND status IN ('Allocated', 'Partially collected')
                """,
                (as_of_date,),
            ).fetchall()
            changed = 0
            for row in rows:
                if row["allocated_quantity"] - row["collected_quantity"] - row["released_quantity"] > 0:
                    connection.execute(
                        "UPDATE reservations SET status = 'Expired' WHERE reservation_id = ?",
                        (row["reservation_id"],),
                    )
                    connection.execute(
                        """
                        INSERT INTO reservation_events
                            (event_id, reservation_id, event_type, quantity, details, created_at)
                        VALUES (?, ?, 'expired', 0, 'Deadline passed; stock not released', ?)
                        """,
                        (uuid.uuid4().hex, row["reservation_id"], self._now()),
                    )
                    changed += 1
            return changed

    def recovery_candidates(self, as_of_date: str) -> list[dict[str, Any]]:
        review_date = self._date(as_of_date)
        if review_date > date.today():
            raise InventoryStoreError("Recovery review date cannot be in the future.")
        self.refresh_expired_reservations(as_of_date)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT v.*, c.display_name, c.status AS customer_status,
                       p.name AS product_name,
                       (v.allocated_quantity - v.collected_quantity - v.released_quantity)
                           AS potentially_recoverable
                FROM reservations v
                JOIN customers c ON c.customer_id = v.customer_id
                JOIN products p ON p.product_id = v.product_id
                WHERE v.collection_deadline < ?
                  AND v.status = 'Expired'
                  AND v.allocated_quantity > v.collected_quantity + v.released_quantity
                ORDER BY v.collection_deadline, v.created_at
                """,
                (as_of_date,),
            ).fetchall()
        return [dict(row) for row in rows]

    def create_recovery_proposal(
        self,
        reservation_id: str,
        as_of_date: str,
        customer_contact_verified: bool,
        physical_stock_verified: bool,
        request: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        review_date = self._date(as_of_date)
        if review_date > date.today():
            raise InventoryStoreError("Recovery review date cannot be in the future.")
        if not customer_contact_verified or not physical_stock_verified:
            raise InventoryStoreError(
                "Verify customer status and physical stock before proposing recovery."
            )
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM proposals WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing:
                return dict(existing)
            reservation = connection.execute(
                """
                SELECT v.*, c.status AS customer_status
                FROM reservations v JOIN customers c ON c.customer_id = v.customer_id
                WHERE v.reservation_id = ?
                """,
                (reservation_id,),
            ).fetchone()
            if not reservation or reservation["collection_deadline"] >= as_of_date:
                raise InventoryStoreError("Reservation is not past its collection deadline.")
            remaining = (
                reservation["allocated_quantity"]
                - reservation["collected_quantity"]
                - reservation["released_quantity"]
            )
            if remaining <= 0 or reservation["status"] != "Expired":
                raise InventoryStoreError("No unreleased expired quantity remains.")
            metrics = self._metrics(connection, reservation["product_id"])
            if metrics["reserved_stock"] < remaining or metrics["physical_stock"] < remaining:
                raise InventoryStoreError("Ledger balances do not support the proposed release.")
            window = connection.execute(
                "SELECT recovery_policy FROM delivery_windows WHERE distribution_date = ?",
                (reservation["distribution_date"],),
            ).fetchone()
            if not window or not window["recovery_policy"].strip():
                raise InventoryStoreError("A manager-approved recovery policy is required.")
            proposal_id = "REC-" + uuid.uuid4().hex[:12].upper()
            payload = {
                "reservation_id": reservation_id,
                "quantity": remaining,
                "as_of_date": as_of_date,
                "customer_status": reservation["customer_status"],
                "customer_contact_verified": True,
                "physical_stock_verified": True,
                "recovery_policy": window["recovery_policy"],
            }
            connection.execute(
                """
                INSERT INTO proposals (
                    proposal_id, idempotency_key, operation_type, product_id,
                    distribution_date, status, request, payload_json, risk_level,
                    risk_reason, created_at
                ) VALUES (?, ?, 'recovery', ?, ?, 'pending', ?, ?, 'high', ?, ?)
                """,
                (
                    proposal_id,
                    idempotency_key,
                    reservation["product_id"],
                    reservation["distribution_date"],
                    request.strip(),
                    json.dumps(payload),
                    "A reservation release changes commitments and may affect waiting customers.",
                    self._now(),
                ),
            )
            self._audit(
                connection,
                "propose_recovery",
                proposal_id,
                {"reservation_id": reservation_id, "quantity": remaining},
            )
            return dict(connection.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
            ).fetchone())

    def approve_recovery(self, proposal_id: str, as_of_date: str) -> int:
        approval_date = self._date(as_of_date)
        with self._transaction() as connection:
            proposal = connection.execute(
                "SELECT * FROM proposals WHERE proposal_id = ? AND operation_type = 'recovery'",
                (proposal_id,),
            ).fetchone()
            if not proposal or proposal["status"] != "pending":
                raise InventoryStoreError("Recovery proposal is missing or no longer pending.")
            payload = json.loads(proposal["payload_json"])
            proposal_date = self._date(payload["as_of_date"])
            if approval_date < proposal_date:
                raise StaleProposalError("Approval date precedes the recovery review date.")
            if approval_date > date.today():
                raise InventoryStoreError("Recovery approval date cannot be in the future.")
            review_date = approval_date.isoformat()
            if approval_date < self._date(proposal["distribution_date"]):
                raise StaleProposalError("Recovery review date precedes the distribution date.")
            reservation = connection.execute(
                """
                SELECT v.*, c.status AS customer_status
                FROM reservations v JOIN customers c ON c.customer_id = v.customer_id
                WHERE v.reservation_id = ?
                """,
                (payload["reservation_id"],),
            ).fetchone()
            if (
                not reservation
                or self._date(reservation["collection_deadline"]) >= approval_date
                or reservation["status"] != "Expired"
                or reservation["customer_status"] != payload["customer_status"]
            ):
                raise StaleProposalError("Reservation state changed. Recheck recovery eligibility.")
            remaining = (
                reservation["allocated_quantity"]
                - reservation["collected_quantity"]
                - reservation["released_quantity"]
            )
            if remaining != payload["quantity"]:
                raise StaleProposalError("Recoverable quantity changed. Recalculate the proposal.")
            metrics = self._metrics(connection, reservation["product_id"])
            if (
                metrics["reserved_stock"] < remaining
                or metrics["physical_stock"] < remaining
            ):
                raise StaleProposalError(
                    "Verified stock or reserved balance changed. No stock was released."
                )
            self._ledger(
                connection,
                reservation["product_id"],
                "release",
                0,
                -remaining,
                "reservation",
                reservation["reservation_id"],
                f"recovery:{proposal_id}",
                review_date,
                "Manager-approved recovery; physical stock unchanged",
            )
            connection.execute(
                "UPDATE reservations SET released_quantity = released_quantity + ?, status = 'Expired' "
                "WHERE reservation_id = ?",
                (remaining, reservation["reservation_id"]),
            )
            connection.execute(
                """
                INSERT INTO reservation_events
                    (event_id, reservation_id, event_type, quantity, details, created_at)
                VALUES (?, ?, 'released', ?, ?, ?)
                """,
                (
                    uuid.uuid4().hex,
                    reservation["reservation_id"],
                    remaining,
                    proposal_id,
                    self._now(),
                ),
            )
            connection.execute(
                "UPDATE proposals SET status = 'approved', decided_at = ? WHERE proposal_id = ?",
                (self._now(), proposal_id),
            )
            allocated = connection.execute(
                "SELECT COALESCE(SUM(allocated_quantity - released_quantity), 0) AS total "
                "FROM reservations WHERE registration_id = ?",
                (reservation["registration_id"],),
            ).fetchone()["total"]
            registration = connection.execute(
                "SELECT requested_quantity, status FROM registrations WHERE registration_id = ?",
                (reservation["registration_id"],),
            ).fetchone()
            if registration and registration["status"] != "Cancelled":
                remaining_demand = max(0, registration["requested_quantity"] - allocated)
                connection.execute(
                    "UPDATE registrations SET status = ?, updated_at = ? WHERE registration_id = ?",
                    (
                        "Allocated" if remaining_demand == 0 else "Waiting list",
                        self._now(),
                        reservation["registration_id"],
                    ),
                )
                connection.execute(
                    "UPDATE waiting_list SET fulfilled_quantity = ?, status = ? "
                    "WHERE registration_id = ?",
                    (
                        allocated,
                        "fulfilled" if remaining_demand == 0 else "waiting",
                        reservation["registration_id"],
                    ),
                )
            self._audit(
                connection,
                "approve_recovery",
                proposal_id,
                {"reservation_id": reservation["reservation_id"], "quantity": remaining},
            )
            return remaining

    def waiting_list(
        self,
        product_id: str | None = None,
        distribution_date: str | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT w.*, r.distribution_date, r.requested_quantity,
                   c.display_name, p.name AS product_name
            FROM waiting_list w
            JOIN registrations r ON r.registration_id = w.registration_id
            JOIN customers c ON c.customer_id = w.customer_id
            JOIN products p ON p.product_id = w.product_id
            WHERE w.status IN ('waiting', 'offered')
        """
        params: tuple[Any, ...] = ()
        if product_id:
            query += " AND w.product_id = ?"
            params = (*params, product_id)
        if distribution_date:
            self._date(distribution_date)
            query += " AND r.distribution_date = ?"
            params = (*params, distribution_date)
        window = self.get_window(distribution_date) if distribution_date else None
        if window and window["allocation_policy"] == "PRIORITY":
            query += (
                " ORDER BY CASE w.priority WHEN 'urgent' THEN 0 "
                "WHEN 'priority' THEN 1 ELSE 2 END, w.created_at, w.waiting_id"
            )
        else:
            query += " ORDER BY w.created_at, w.waiting_id"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        result = []
        for index, row in enumerate(rows, start=1):
            item = dict(row)
            item["position"] = index
            item["remaining_quantity"] = max(
                0, item["requested_quantity"] - item["fulfilled_quantity"]
            )
            result.append(item)
        return result

    def daily_snapshot(self, product_id: str, close_date: str) -> dict[str, Any]:
        self._date(close_date)
        with self._connect() as connection:
            product = connection.execute(
                "SELECT 1 FROM products WHERE product_id = ? AND active = 1",
                (product_id,),
            ).fetchone()
            if not product:
                raise InventoryStoreError("Product was not found or is inactive.")
            opening = connection.execute(
                """
                SELECT COALESCE(SUM(physical_delta), 0) AS total
                FROM stock_ledger WHERE product_id = ? AND effective_date < ?
                """,
                (product_id, close_date),
            ).fetchone()["total"]
            movements = connection.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN movement_type = 'receipt' THEN physical_delta ELSE 0 END), 0) AS receipts,
                    COALESCE(SUM(CASE WHEN movement_type = 'collection' THEN -physical_delta ELSE 0 END), 0) AS collections,
                    COALESCE(SUM(CASE WHEN movement_type = 'adjustment' THEN physical_delta ELSE 0 END), 0) AS adjustments,
                    COALESCE(SUM(CASE WHEN movement_type = 'allocation' THEN reserved_delta ELSE 0 END), 0) AS allocations,
                    COALESCE(SUM(CASE WHEN movement_type = 'release' THEN -reserved_delta ELSE 0 END), 0) AS releases
                FROM stock_ledger WHERE product_id = ? AND effective_date = ?
                """,
                (product_id, close_date),
            ).fetchone()
            previous_close = connection.execute(
                """
                SELECT close_date, verified_closing FROM daily_closings
                WHERE product_id = ? AND close_date < ?
                ORDER BY close_date DESC LIMIT 1
                """,
                (product_id, close_date),
            ).fetchone()
            post_close_movements = 0
            if previous_close:
                post_close_movements = connection.execute(
                    """
                    SELECT COALESCE(SUM(physical_delta), 0) AS total
                    FROM stock_ledger
                    WHERE product_id = ? AND effective_date > ? AND effective_date < ?
                    """,
                    (product_id, previous_close["close_date"], close_date),
                ).fetchone()["total"]
        opening_stock = (
            previous_close["verified_closing"] + post_close_movements
            if previous_close
            else opening
        )
        calculated = (
            opening_stock + movements["receipts"] - movements["collections"]
            + movements["adjustments"]
        )
        if calculated < 0:
            raise InventoryStoreError("Calculated closing stock cannot be negative.")
        return {
            "product_id": product_id,
            "date": close_date,
            "opening_stock": opening_stock,
            "confirmed_receipts": movements["receipts"],
            "allocated_quantity": movements["allocations"],
            "collected_quantity": movements["collections"],
            "released_quantity": movements["releases"],
            "adjustment_quantity": movements["adjustments"],
            "calculated_closing": calculated,
            "next_day_opening": calculated,
        }

    def close_day(
        self,
        product_id: str,
        close_date: str,
        verified_physical: int,
        explanation: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        if isinstance(verified_physical, bool) or not isinstance(verified_physical, int) or verified_physical < 0:
            raise InventoryStoreError("Verified physical stock must be a non-negative whole number.")
        snapshot = self.daily_snapshot(product_id, close_date)
        delta = verified_physical - snapshot["calculated_closing"]
        if delta:
            if not explanation.strip():
                raise InventoryStoreError("Explain any physical-count discrepancy before review.")
            return self._create_close_proposal(
                product_id,
                close_date,
                verified_physical,
                delta,
                explanation,
                idempotency_key,
                snapshot,
            )
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM daily_closings WHERE close_date = ? AND product_id = ?",
                (close_date, product_id),
            ).fetchone()
            if existing:
                return dict(existing)
            self._insert_daily_close(connection, snapshot, verified_physical, 0)
            self._audit(
                connection,
                "close_day_reconciled",
                f"{close_date}:{product_id}",
                {"verified_physical": verified_physical},
            )
        return {**snapshot, "verified_closing": verified_physical, "reconciled": 1}

    def _create_close_proposal(
        self,
        product_id: str,
        close_date: str,
        verified_physical: int,
        delta: int,
        explanation: str,
        idempotency_key: str,
        snapshot: dict[str, Any],
    ) -> dict[str, Any]:
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM proposals WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing:
                return dict(existing)
            proposal_id = "CLOSE-" + uuid.uuid4().hex[:12].upper()
            payload = {
                "verified_physical": verified_physical,
                "adjustment": delta,
                "snapshot": snapshot,
                "explanation": explanation.strip(),
            }
            connection.execute(
                """
                INSERT INTO proposals (
                    proposal_id, idempotency_key, operation_type, product_id,
                    distribution_date, status, request, payload_json, risk_level,
                    risk_reason, created_at
                ) VALUES (?, ?, 'daily_close', ?, ?, 'pending', ?, ?, 'high', ?, ?)
                """,
                (
                    proposal_id,
                    idempotency_key,
                    product_id,
                    close_date,
                    explanation.strip(),
                    json.dumps(payload),
                    "Physical count differs from the ledger; approval is required for an adjustment.",
                    self._now(),
                ),
            )
            self._audit(
                connection,
                "propose_daily_adjustment",
                proposal_id,
                {"adjustment": delta, "verified_physical": verified_physical},
            )
            return dict(connection.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
            ).fetchone())

    @staticmethod
    def _insert_daily_close(
        connection: sqlite3.Connection,
        snapshot: dict[str, Any],
        verified_physical: int,
        adjustment: int,
    ) -> None:
        connection.execute(
            """
            INSERT INTO daily_closings (
                close_date, product_id, opening_stock, confirmed_receipts,
                allocated_quantity, collected_quantity, released_quantity,
                adjustment_quantity, calculated_closing, verified_closing,
                next_day_opening, reconciled, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snapshot["date"],
                snapshot["product_id"],
                snapshot["opening_stock"],
                snapshot["confirmed_receipts"],
                snapshot["allocated_quantity"],
                snapshot["collected_quantity"],
                snapshot["released_quantity"],
                adjustment,
                verified_physical,
                verified_physical,
                verified_physical,
                1,
                InventoryStore._now(),
            ),
        )

    def approve_daily_close(self, proposal_id: str) -> dict[str, Any]:
        with self._transaction() as connection:
            proposal = connection.execute(
                "SELECT * FROM proposals WHERE proposal_id = ? AND operation_type = 'daily_close'",
                (proposal_id,),
            ).fetchone()
            if not proposal or proposal["status"] != "pending":
                raise InventoryStoreError("Daily-close proposal is missing or no longer pending.")
            payload = json.loads(proposal["payload_json"])
            snapshot = payload["snapshot"]
            current = self.daily_snapshot(
                proposal["product_id"],
                proposal["distribution_date"],
            )
            if current["calculated_closing"] != snapshot["calculated_closing"]:
                raise StaleProposalError("Ledger movements changed. Reconcile this day again.")
            metrics = self._metrics(connection, proposal["product_id"])
            adjustment = payload["adjustment"]
            if metrics["physical_stock"] + adjustment < metrics["reserved_stock"]:
                raise InventoryStoreError(
                    "Adjustment would leave less physical stock than active commitments."
                )
            self._ledger(
                connection,
                proposal["product_id"],
                "adjustment",
                adjustment,
                0,
                "daily_close",
                proposal_id,
                f"close-adjustment:{proposal_id}",
                proposal["distribution_date"],
                payload["explanation"],
            )
            self._insert_daily_close(
                connection,
                snapshot,
                payload["verified_physical"],
                adjustment,
            )
            connection.execute(
                "UPDATE proposals SET status = 'approved', decided_at = ? WHERE proposal_id = ?",
                (self._now(), proposal_id),
            )
            self._audit(
                connection,
                "approve_daily_adjustment",
                proposal_id,
                {"adjustment": adjustment, "verified_physical": payload["verified_physical"]},
            )
            return {
                **snapshot,
                "verified_closing": payload["verified_physical"],
                "adjustment_quantity": adjustment,
                "next_day_opening": payload["verified_physical"],
                "reconciled": 1,
            }

    def daily_closings(self, product_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM daily_closings"
        params: tuple[Any, ...] = ()
        if product_id:
            query += " WHERE product_id = ?"
            params = (product_id,)
        query += " ORDER BY close_date DESC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def stock_ledger(self, product_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        query = "SELECT * FROM stock_ledger"
        params: list[Any] = []
        if product_id:
            query += " WHERE product_id = ?"
            params.append(product_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(int(limit), 500)))
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def audit_history(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM audit_log ORDER BY created_at DESC LIMIT ?",
                (max(1, min(int(limit), 500)),),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["details"] = json.loads(item.pop("details_json"))
            result.append(item)
        return result
