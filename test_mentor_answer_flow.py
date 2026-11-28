from __future__ import annotations

import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mentor_demo
from engine import AmbiguityFirewallEngine
from inventory_store import InventoryStore


class MentorAnswerFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = SimpleNamespace(
            mentor_proposal=None,
            mentor_proposal_error=None,
            mentor_result=None,
            mentor_images=None,
            mentor_action_history=[],
        )
        self.state_patch = patch.object(mentor_demo.st, "session_state", self.state)
        self.state_patch.start()
        self.addCleanup(self.state_patch.stop)

    def test_content_requests_get_answers_without_action_proposals(self) -> None:
        engine = AmbiguityFirewallEngine()
        selected = mentor_demo.Interpretation(
            id="car",
            label="Car brand",
            description="Jaguar automobiles",
            rewritten_prompt="Explain the Jaguar automobile brand.",
        )
        confirmed = mentor_demo.compose_confirmed_intent(
            "jaguar",
            "Focus on the brand's history.",
            selected,
        )
        with patch.object(
            engine,
            "generate_final_answer",
            return_value={"ok": "true", "answer": "Jaguar is an automotive marque."},
        ) as generate:
            result = mentor_demo.process_confirmed_agent_request(
                engine,
                "jaguar",
                confirmed,
            )

        self.assertEqual(result["task_type"], "answer")
        self.assertIn("Jaguar is an automotive marque", result["answer"])
        self.assertEqual(generate.call_count, 1)
        self.assertIn(selected.rewritten_prompt, generate.call_args.args[0])
        self.assertIn("Focus on the brand's history.", generate.call_args.args[0])
        self.assertIsNone(self.state.mentor_proposal)

    def test_empty_request_stops_before_ambiguity_or_answer_generation(self) -> None:
        engine = AmbiguityFirewallEngine()
        with (
            patch.object(engine, "detect_ambiguity") as detect,
            patch.object(mentor_demo, "render_notice") as notice,
        ):
            mentor_demo.handle_new_agent_request(engine, True, "   ")

        detect.assert_not_called()
        notice.assert_called_once()

    def test_classifier_separates_drafts_from_explicit_actions(self) -> None:
        self.assertEqual(
            mentor_demo.classify_agent_task(
                "Prepare a report and show it as a draft. Do not send it."
            ),
            "answer",
        )
        self.assertEqual(
            mentor_demo.classify_agent_task(
                "Prepare the report and send it to the manager."
            ),
            "action",
        )
        self.assertEqual(
            mentor_demo.classify_agent_task("Explain how to send a report."),
            "answer",
        )

    def test_answer_remains_visible_when_separate_proposal_json_is_invalid(self) -> None:
        engine = AmbiguityFirewallEngine()
        with patch.object(
            engine,
            "generate_final_answer",
            side_effect=[
                {"ok": "true", "answer": "Draft report: Jaguar brand overview."},
                {"ok": "true", "answer": "This is not proposal JSON."},
            ],
        ):
            result = mentor_demo.process_confirmed_agent_request(
                engine,
                "Prepare a Jaguar report and send it to the manager.",
                "Prepare a Jaguar report and send it to the manager.",
            )

        self.assertIn("Draft report: Jaguar brand overview.", result["answer"])
        self.assertIn("not valid JSON", result["proposal_error"])
        self.assertIsNone(self.state.mentor_proposal)
        self.assertEqual(self.state.mentor_result["answer"], result["answer"])

    def test_inventory_summary_uses_real_ledger_totals_and_requested_bullet_count(self) -> None:
        with TemporaryDirectory() as temp_dir:
            store = InventoryStore(Path(temp_dir) / "inventory.sqlite3")
            answer, error, source = mentor_demo.generate_actual_answer(
                AmbiguityFirewallEngine(),
                "Summarize sample inventory data in 5 bullet points.",
                "Summarize sample inventory data in 5 bullet points.",
                store,
            )

        self.assertEqual(error, "")
        self.assertEqual(source, "Synthetic SQLite inventory ledger")
        self.assertEqual(sum(line.startswith("- ") for line in answer.splitlines()), 5)
        self.assertIn("116 units", answer)
        self.assertIn("calculated from the demo's synthetic SQLite ledger", answer)

    def test_allocation_answer_requires_context_and_does_not_reserve_stock(self) -> None:
        with TemporaryDirectory() as temp_dir:
            store = InventoryStore(Path(temp_dir) / "inventory.sqlite3")
            answer, error, _ = mentor_demo.generate_actual_answer(
                AmbiguityFirewallEngine(),
                "Allocate 170 items among customers according to priority.",
                "Allocate 170 items among customers according to priority.",
                store,
            )
            metrics_before = store.inventory_metrics("KB-204")

        self.assertEqual(error, "")
        self.assertIn("a product SKU", answer)
        self.assertIn("a distribution date", answer)
        self.assertIn("define what priority means", answer)
        self.assertEqual(metrics_before["reserved_stock"], 0)

    def test_allocation_preview_uses_configured_ledger_and_is_read_only(self) -> None:
        with TemporaryDirectory() as temp_dir:
            store = InventoryStore(Path(temp_dir) / "inventory.sqlite3")
            today = date.today()
            distribution = today + timedelta(days=2)
            store.configure_window(
                distribution.isoformat(),
                today.isoformat(),
                (distribution + timedelta(days=2)).isoformat(),
                "PRIORITY",
                True,
                "Urgent registrations are served first.",
                "FIFO",
                "Manager checks customer status and physical stock.",
            )
            store.create_registration(
                "C-777",
                "Synthetic Priority Customer",
                "KB-204",
                15,
                distribution.isoformat(),
                "urgent",
                True,
                "Demo-only allocation preview.",
                "mentor-preview-registration",
            )
            request = f"Allocate for KB-204 on {distribution.isoformat()} by priority."
            answer, error, _ = mentor_demo.generate_actual_answer(
                AmbiguityFirewallEngine(),
                request,
                request,
                store,
            )
            metrics_after = store.inventory_metrics("KB-204", distribution.isoformat())

        self.assertEqual(error, "")
        self.assertIn("Read-only allocation preview", answer)
        self.assertIn("Urgent registrations are served first", answer)
        self.assertIn("15 units", answer)
        self.assertEqual(metrics_after["reserved_stock"], 0)

    def test_approval_is_recorded_without_executing_proposal(self) -> None:
        proposal = {
            "proposal_id": "test1234",
            "proposed_action": "Send the report to the manager.",
            "status": "Awaiting human approval",
        }

        mentor_demo.record_proposal_decision(proposal, "approve")

        self.assertEqual(proposal["status"], "Approved for demo · no action executed")
        self.assertEqual(len(self.state.mentor_action_history), 1)
        self.assertEqual(
            self.state.mentor_action_history[0]["decision"],
            "Approved for demo only",
        )


if __name__ == "__main__":
    unittest.main()
