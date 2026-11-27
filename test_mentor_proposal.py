from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mentor_demo
from engine import AmbiguityFirewallEngine


class MentorProposalTests(unittest.TestCase):
    def test_create_proposal_parses_fenced_json_and_keeps_explanation_fields(self) -> None:
        expected = {
            "intent_summary": "The topic is known, but the desired outcome is unclear.",
            "proposed_action": "Ask what aspect the user wants to explore.",
            "proposed_steps": ["Ask a focused question.", "Proceed after scope is confirmed."],
            "rationale": "A focused follow-up avoids inventing the user's goal.",
            "expected_outcome": "The user confirms the intended Jaguar topic.",
            "risk_level": "low",
            "assumptions": [],
            "risks_or_uncertainties": ["The desired scope is not specified."],
            "human_approval_scope": "Confirm scope and verify any current facts.",
            "human_review_required": True,
        }
        fenced_answer = f"```json\n{json.dumps(expected)}\n```"
        engine = AmbiguityFirewallEngine()

        with (
            patch.object(
                engine,
                "generate_final_answer",
                return_value={"ok": "true", "answer": fenced_answer},
            ) as generate,
            patch.object(mentor_demo.st, "session_state", SimpleNamespace()) as state,
        ):
            self.assertTrue(
                mentor_demo.create_proposal(
                    engine,
                    "jaguar",
                    "The user is asking about the Jaguar automotive brand.",
                )
            )

        proposal = state.mentor_proposal
        self.assertEqual(proposal["format_version"], 3)
        self.assertEqual(proposal["intent_summary"], expected["intent_summary"])
        self.assertEqual(proposal["proposed_steps"], expected["proposed_steps"])
        self.assertEqual(proposal["expected_outcome"], expected["expected_outcome"])
        self.assertEqual(
            proposal["risks_or_uncertainties"],
            expected["risks_or_uncertainties"],
        )
        self.assertEqual(
            proposal["human_approval_scope"],
            expected["human_approval_scope"],
        )
        self.assertIn("Do not invent", generate.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
