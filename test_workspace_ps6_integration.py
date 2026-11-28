"""Integration checks for the PS-1/PS-2/PS-3 use of the original PS-6 engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mentor_demo
from engine import AmbiguityResult, Interpretation, SuggestedPreference
from inventory_store import InventoryStore
from knowledge_intelligence import SourceDocument, SourcePage


def make_ambiguous(prompt: str, suggestion: SuggestedPreference | None = None) -> AmbiguityResult:
    return AmbiguityResult(
        is_ambiguous=True,
        original_prompt=prompt,
        literal_meaning="The request can be read in more than one way.",
        confusing_words=["section"],
        interpretations=[
            Interpretation(
                id="interpret_1",
                label="Section of the report",
                description="A specific part of the supplied report.",
                rewritten_prompt=f"Apply the request to the report section. ({prompt})",
            )
        ],
        suggested_preference=suggestion,
    )


def make_clear(prompt: str) -> AmbiguityResult:
    return AmbiguityResult(
        is_ambiguous=False,
        original_prompt=prompt,
        literal_meaning="The request has one clear meaning.",
        confusing_words=[],
        interpretations=[],
        suggested_preference=None,
    )


KNOWLEDGE_JSON = json.dumps(
    {
        "decision": "Proceed with the grounded brief.",
        "executive_summary": "The review reports a measurable improvement.",
        "key_claims": [
            {
                "claim": "The review reports a measurable improvement.",
                "document": "review.md",
                "page": 1,
                "quote": "The review reports a measurable improvement in cycle time.",
            }
        ],
        "key_concepts": [{"name": "Cycle time", "explanation": "Elapsed time per case."}],
        "concept_relationships": ["Cycle time -> improved by -> workflow change"],
        "important_findings": ["Cycle time improved."],
        "research_questions": ["Was the sample representative?"],
        "plain_language": "The process became faster.",
        "remaining_uncertainties": ["Sample size is not reported."],
        "recommended_actions": ["Verify the sample before rollout."],
    }
)

NON_INVENTORY_PROPOSAL_JSON = json.dumps(
    {
        "intent_summary": "Draft the requested project update.",
        "proposed_action": "Draft a concise project update for the team.",
        "proposed_steps": ["Collect the confirmed milestones and draft the update."],
        "rationale": "The request asks for a written update.",
        "expected_outcome": "A reviewable project update draft.",
        "risk_level": "low",
        "assumptions": ["The audience is the project team."],
        "risks_or_uncertainties": ["Some milestone dates may need verification."],
        "human_approval_scope": "Review the draft before sharing it.",
        "human_review_required": True,
    }
)

PROPOSAL_JSON = json.dumps(
    {
        "intent_summary": "Prepare the requested deliverable.",
        "proposed_action": "Reserve 50 units of KB-204 for the customer.",
        "proposed_steps": ["Verify the customer and stock before reserving."],
        "rationale": "The request names a quantity and a product.",
        "expected_outcome": "A reviewed reservation proposal.",
        "risk_level": "high",
        "assumptions": ["The requested quantity is intentional."],
        "risks_or_uncertainties": ["The requested quantity may exceed available stock."],
        "human_approval_scope": "Verify stock, customer eligibility, and allocation policy.",
        "human_review_required": True,
    }
)


class FakeEngine:
    def __init__(self, ambiguity: AmbiguityResult, answer: str = KNOWLEDGE_JSON):
        self.ambiguity = ambiguity
        self.answer = answer
        self.detect_calls: list[tuple[str, str]] = []
        self.answer_calls: list[str] = []

    def detect_ambiguity(self, prompt: str, user_id: str = "default") -> AmbiguityResult:
        self.detect_calls.append((prompt, user_id))
        return self.ambiguity

    def generate_final_answer(self, prompt: str) -> dict[str, str]:
        self.answer_calls.append(prompt)
        return {"ok": "true", "error": "", "answer": self.answer}

    def _parse_json_response(self, text: str):
        return json.loads(text)


class KnowledgeWorkspacePS6Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.document = SourceDocument(
            name="review.md",
            pages=[
                SourcePage(
                    document="review.md",
                    page=1,
                    text=(
                        "The review reports a measurable improvement in cycle time. "
                        "The sample size is not reported."
                    ),
                )
            ],
        )
        self.session = SimpleNamespace(
            knowledge_pending_intent=None,
            knowledge_decision_pack=None,
            mentor_knowledge_result="",
        )

    def test_ambiguous_knowledge_request_pauses_before_analysis(self) -> None:
        engine = FakeEngine(make_ambiguous("Summarize the section."))

        with patch.object(mentor_demo.st, "session_state", self.session):
            mentor_demo.queue_knowledge_analysis(
                engine,
                True,
                "Summarize the section.",
                [self.document],
                ["Executive summary"],
            )

        self.assertIsNotNone(self.session.knowledge_pending_intent)
        self.assertIsNone(self.session.knowledge_decision_pack)
        self.assertEqual(engine.answer_calls, [])
        self.assertEqual(engine.detect_calls[0][1], "mentor_knowledge_user")

    def test_clear_knowledge_request_runs_analysis_once(self) -> None:
        engine = FakeEngine(make_clear("Analyze the attached review and cite page 1."))

        with patch.object(mentor_demo.st, "session_state", self.session):
            mentor_demo.queue_knowledge_analysis(
                engine,
                True,
                "Analyze the attached review and cite page 1.",
                [self.document],
                ["Executive summary"],
            )

        self.assertIsNone(self.session.knowledge_pending_intent)
        self.assertIsNotNone(self.session.knowledge_decision_pack)
        self.assertEqual(len(engine.answer_calls), 1)
        self.assertEqual(engine.detect_calls[0][1], "mentor_knowledge_user")

    def test_preference_hint_does_not_auto_run_analysis(self) -> None:
        suggestion = SuggestedPreference(
            interpretation_id="interpret_1",
            label="Section of the report",
            reason="Chosen three times before.",
            confidence=0.9,
        )
        engine = FakeEngine(make_ambiguous("Summarize the section.", suggestion))

        with patch.object(mentor_demo.st, "session_state", self.session):
            mentor_demo.queue_knowledge_analysis(
                engine,
                True,
                "Summarize the section.",
                [self.document],
                ["Executive summary"],
            )

        self.assertIsNotNone(self.session.knowledge_pending_intent)
        self.assertEqual(engine.answer_calls, [])
        stored = self.session.knowledge_pending_intent["result"]["suggested_preference"]
        self.assertEqual(stored["label"], "Section of the report")


class InventoryWorkspacePS6Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = InventoryStore(Path(self.temp_dir.name) / "inventory.sqlite3")
        self.session = SimpleNamespace(
            inventory_analysis_pending=None,
            inventory_analysis_pack=None,
        )

    def test_ambiguous_inventory_request_pauses_before_validation(self) -> None:
        engine = FakeEngine(make_ambiguous("Give priority to important customers."))

        with patch.object(mentor_demo.st, "session_state", self.session):
            mentor_demo.queue_inventory_analysis(
                engine,
                self.store,
                True,
                "Give priority to important customers.",
            )

        self.assertIsNotNone(self.session.inventory_analysis_pending)
        self.assertIsNone(self.session.inventory_analysis_pack)
        self.assertEqual(engine.answer_calls, [])
        self.assertEqual(engine.detect_calls[0][1], "mentor_inventory_analyst")

    def test_clear_inventory_request_builds_ledger_decision_pack(self) -> None:
        engine = FakeEngine(make_clear("Check stock for KB-204."))

        with patch.object(mentor_demo.st, "session_state", self.session):
            mentor_demo.queue_inventory_analysis(
                engine,
                self.store,
                True,
                "Check stock for KB-204.",
            )

        self.assertIsNone(self.session.inventory_analysis_pending)
        pack = self.session.inventory_analysis_pack
        self.assertIsNotNone(pack)
        self.assertEqual(pack.products[0]["product_id"], "KB-204")
        self.assertEqual(engine.answer_calls, [])


class ProposalValidationIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = InventoryStore(Path(self.temp_dir.name) / "inventory.sqlite3")
        self.session = SimpleNamespace(
            mentor_proposal=None,
            mentor_proposal_error=None,
        )

    def test_proposal_above_stock_is_attached_and_blocking(self) -> None:
        engine = FakeEngine(make_clear("unused"), PROPOSAL_JSON)

        with patch.object(mentor_demo.st, "session_state", self.session):
            created = mentor_demo.create_proposal(
                engine,
                "Reserve 50 units of KB-204 for the customer.",
                "Reserve 50 units of KB-204.",
                self.store,
            )

        self.assertTrue(created)
        self.assertIs(self.session.mentor_proposal["human_review_required"], True)
        validation = self.session.mentor_proposal["validation"]
        self.assertTrue(validation["applicable"])
        self.assertTrue(validation["blocking"])
        codes = {finding["code"] for finding in validation["findings"]}
        self.assertIn("quantity_exceeds_available", codes)
        self.assertNotIn("human_review_missing", codes)

    def test_non_inventory_proposal_validation_is_not_applicable(self) -> None:
        engine = FakeEngine(make_clear("unused"), NON_INVENTORY_PROPOSAL_JSON)
        self.session.mentor_proposal = None

        with patch.object(mentor_demo.st, "session_state", self.session):
            created = mentor_demo.create_proposal(
                engine,
                "Draft a project update for the team.",
                "Draft a project update for the team.",
                self.store,
            )

        self.assertTrue(created)
        validation = self.session.mentor_proposal["validation"]
        self.assertFalse(validation["applicable"])
        self.assertFalse(validation["blocking"])


if __name__ == "__main__":
    unittest.main()
