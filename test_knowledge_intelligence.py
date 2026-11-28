"""Tests for the application-level Knowledge Intelligence layer (PS-1).

PS-6 itself is not exercised here; these tests cover document parsing,
evidence validation, and the decision-pack assembly that runs *after*
the original PS-6 workflow has completed.
"""

from __future__ import annotations

import json
import unittest

from knowledge_intelligence import (
    EvidenceClaim,
    KnowledgeDecisionPack,
    build_knowledge_decision_pack,
    build_knowledge_prompt,
    knowledge_pack_to_markdown,
    parse_source_document,
    validate_claims,
)


class FakeEngine:
    """Minimal stand-in for AmbiguityFirewallEngine.generate_final_answer."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def generate_final_answer(self, prompt: str) -> dict[str, str]:
        self.prompts.append(prompt)
        return {"ok": "true", "error": "", "answer": self.answer}


def sample_pack_payload() -> dict:
    return {
        "decision": "The source recommends verifying every claim before sharing.",
        "executive_summary": "A review team checks AI summaries against their source.",
        "key_claims": [
            {
                "claim": "Reviewers verify that each key claim appears in the source.",
                "document": "review.md",
                "page": 1,
                "quote": "Reviewers verify that each key claim appears in the source.",
            },
            {
                "claim": "The process adds new facts.",
                "document": "review.md",
                "page": 2,
                "quote": "The process adds new facts.",
            },
        ],
        "key_concepts": [{"name": "Evidence check", "explanation": "Comparing claims with sources."}],
        "concept_relationships": ["Evidence check -> supports -> trustworthy summary"],
        "important_findings": ["Unsupported claims are marked as unverified."],
        "research_questions": ["How often do reviewers miss unsupported claims?"],
        "plain_language": "Check the summary against the document before trusting it.",
        "remaining_uncertainties": ["The source does not report error rates."],
        "recommended_actions": ["Require a page citation for every factual claim."],
    }


class SourceParsingTests(unittest.TestCase):
    def test_parse_pages_from_form_feed(self) -> None:
        document = parse_source_document(
            "notes.txt",
            "Page one text.\fPage two text.\fPage three text.",
        )

        self.assertEqual(document.name, "notes.txt")
        self.assertEqual(document.page_count, 3)
        self.assertEqual([page.page for page in document.pages], [1, 2, 3])
        self.assertIn("Page two text.", document.pages[1].text)

    def test_parse_pages_from_explicit_markers(self) -> None:
        document = parse_source_document(
            "report.md",
            "Intro text.\n\n--- Page 2 ---\nSecond page text.\n\n[Page 3]\nThird page text.",
        )

        self.assertEqual(document.page_count, 3)
        self.assertEqual(document.pages[0].text, "Intro text.")
        self.assertEqual(document.pages[1].text, "Second page text.")
        self.assertEqual(document.pages[2].text, "Third page text.")

    def test_parse_single_page_when_no_markers(self) -> None:
        document = parse_source_document("plain.txt", "Only one page of content.")

        self.assertEqual(document.page_count, 1)
        self.assertEqual(document.pages[0].page, 1)


class EvidenceValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = (
            parse_source_document(
                "review.md",
                "Reviewers verify that each key claim appears in the source.\f"
                "The team does not add facts that were absent.",
            ),
        )

    def test_supported_claim_matches_whitespace_and_case(self) -> None:
        claims = validate_claims(
            [
                {
                    "claim": "Claims are checked.",
                    "document": "review.md",
                    "page": 1,
                    "quote": "reviewers   verify that EACH key claim appears in the source",
                }
            ],
            self.documents,
        )

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].status, "supported")
        self.assertIn("Page 1", claims[0].reason)

    def test_unsupported_claim_when_quote_is_absent(self) -> None:
        claims = validate_claims(
            [
                {
                    "claim": "The process adds new facts.",
                    "document": "review.md",
                    "page": 2,
                    "quote": "The process adds new facts.",
                }
            ],
            self.documents,
        )

        self.assertEqual(claims[0].status, "unsupported")

    def test_unverifiable_claim_when_page_is_missing(self) -> None:
        claims = validate_claims(
            [
                {
                    "claim": "A claim on a missing page.",
                    "document": "review.md",
                    "page": 9,
                    "quote": "A claim on a missing page.",
                }
            ],
            self.documents,
        )

        self.assertEqual(claims[0].status, "unverifiable")

    def test_short_quote_is_unverifiable(self) -> None:
        claims = validate_claims(
            [{"claim": "Too vague", "document": "review.md", "page": 1, "quote": "the"}],
            self.documents,
        )

        self.assertEqual(claims[0].status, "unverifiable")


class DecisionPackTests(unittest.TestCase):
    def test_prompt_contains_request_pages_and_sections(self) -> None:
        documents = (parse_source_document("review.md", "First page.\fSecond page."),)

        prompt = build_knowledge_prompt(
            "Summarize the key findings.",
            documents,
            ("Executive summary", "Important findings"),
        )

        self.assertIn("Summarize the key findings.", prompt)
        self.assertIn("DOCUMENT: review.md | PAGE 1", prompt)
        self.assertIn("DOCUMENT: review.md | PAGE 2", prompt)
        self.assertIn("Executive summary", prompt)
        self.assertIn("Important findings", prompt)

    def test_build_pack_validates_claims_and_computes_coverage(self) -> None:
        engine = FakeEngine(json.dumps(sample_pack_payload()))
        documents = (
            parse_source_document(
                "review.md",
                "Reviewers verify that each key claim appears in the source.\f"
                "The team does not add facts that were absent.",
            ),
        )

        pack = build_knowledge_decision_pack(
            engine,
            "Summarize the review process.",
            documents,
            ("Executive summary", "Important findings"),
        )

        self.assertIsInstance(pack, KnowledgeDecisionPack)
        self.assertEqual(len(pack.key_claims), 2)
        self.assertEqual(pack.key_claims[0].status, "supported")
        self.assertEqual(pack.key_claims[1].status, "unsupported")
        self.assertAlmostEqual(pack.evidence_coverage, 0.5)
        self.assertEqual(pack.unsupported_claims, 1)
        self.assertEqual(pack.sections, ("Executive summary", "Important findings"))
        self.assertEqual(len(engine.prompts), 1)

    def test_build_pack_falls_back_when_model_returns_plain_text(self) -> None:
        engine = FakeEngine("## Executive summary\nThe source is about review checks.")
        documents = (parse_source_document("review.md", "Review checks happen."),)

        pack = build_knowledge_decision_pack(
            engine,
            "Summarize the source.",
            documents,
            ("Executive summary",),
        )

        self.assertIn("review checks", pack.executive_summary.lower())
        self.assertEqual(pack.key_claims, [])
        self.assertIn("structured", pack.generation_note.lower())

    def test_pack_markdown_includes_evidence_status(self) -> None:
        engine = FakeEngine(json.dumps(sample_pack_payload()))
        documents = (
            parse_source_document(
                "review.md",
                "Reviewers verify that each key claim appears in the source.\f"
                "The team does not add facts that were absent.",
            ),
        )
        pack = build_knowledge_decision_pack(
            engine,
            "Summarize the review process.",
            documents,
            ("Executive summary",),
        )

        markdown = knowledge_pack_to_markdown(pack)

        self.assertIn("Knowledge Decision Pack", markdown)
        self.assertIn("supported", markdown.lower())
        self.assertIn("unsupported", markdown.lower())
        self.assertIn("review.md", markdown)


if __name__ == "__main__":
    unittest.main()
