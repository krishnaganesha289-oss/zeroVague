import io
import json
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from knowledge_intelligence import (
    ContextLengthError,
    KnowledgeConfig,
    NoExtractableTextError,
    OllamaUnavailableError,
    PDFSource,
    analyze_knowledge,
    split_text,
)


class FakePage:
    def __init__(self, text):
        self.text = text

    def extract_text(self):
        return self.text


class FakeReader:
    def __init__(self, pages):
        self.pages = [FakePage(text) for text in pages]


class FakeClient:
    def __init__(
        self,
        *,
        context_threshold=None,
        always_context_error=False,
        return_uncited=False,
    ):
        self.calls = []
        self.successful_calls = []
        self.context_threshold = context_threshold
        self.always_context_error = always_context_error
        self.return_uncited = return_uncited

    def complete(self, messages, *, temperature=0.2):
        self.calls.append(messages)
        user_message = messages[-1]["content"]
        if "SOURCE EXCERPT:" in user_message:
            excerpt = user_message.split("SOURCE EXCERPT:\n", 1)[1]
            if self.always_context_error or (
                self.context_threshold is not None
                and len(excerpt) > self.context_threshold
            ):
                raise RuntimeError(
                    "the prompt is longer than the context length currently available"
                )
            self.successful_calls.append(messages)
            fact = excerpt[:80]
            finding = {
                "finding": "A made-up unsupported claim.",
                "evidence": "not present in this source",
            } if self.return_uncited else {
                "finding": "A source fact.",
                "evidence": fact,
            }
            return json.dumps({
                "important_facts": [finding],
                "key_concepts": [],
                "definitions": [],
                "technical_terms": [],
                "examples": [],
                "relationships": [],
                "research_questions": [],
                "missing_information": [],
            })
        self.successful_calls.append(messages)
        if "SOURCE-GROUNDED FINDINGS (JSON):" in user_message:
            findings_text = user_message.split(
                "SOURCE-GROUNDED FINDINGS (JSON):\n",
                1,
            )[1]
            input_findings = json.loads(findings_text)
            facts = []
            for item in input_findings:
                for fact in item.get("important_facts", []):
                    source = item.get("source")
                    page = item.get("page")
                    if source is None or page is None:
                        refs = fact.get("source_refs", [])
                    else:
                        refs = [{"source": source, "page": page}]
                    facts.append({
                        "finding": fact["finding"],
                        "evidence": fact["evidence"],
                        "source_refs": refs,
                    })
            return json.dumps({
                "important_facts": facts,
                "key_concepts": [],
                "definitions": [],
                "technical_terms": [],
                "examples": [],
                "relationships": [],
                "repeated_concepts": [],
                "contradictions": [],
                "missing_evidence": [],
                "research_questions": [],
                "research_gaps": [],
            })
        if "CONSOLIDATED SOURCE FINDINGS (JSON):" in user_message:
            findings_text = user_message.split(
                "CONSOLIDATED SOURCE FINDINGS (JSON):\n",
                1,
            )[1]
            consolidated = json.loads(findings_text)
            report_findings = []
            for group in consolidated:
                for fact in group.get("important_facts", []):
                    report_findings.append({
                        "text": fact["finding"],
                        "kind": "source_fact",
                        "citations": [
                            {
                                "source": ref["source"],
                                "page": ref["page"],
                                "quote": fact["evidence"],
                            }
                            for ref in fact["source_refs"]
                        ],
                    })
            summary = report_findings[:1]
            return json.dumps({
                "executive_summary": summary,
                "key_concepts": [],
                "concept_relationships": [],
                "important_findings": report_findings,
                "research_questions": [],
                "remaining_uncertainties": [],
            })
        raise AssertionError("Unexpected LLM stage.")


def make_pdf_bytes():
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def make_text_pdf(text):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): writer._add_object(font),
        }),
    })
    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 12 Tf 72 720 Td (" + text.encode("ascii") + b") Tj ET"
    )
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


class KnowledgeIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.config = KnowledgeConfig(
            context_tokens=4096,
            response_reserve_tokens=1024,
            instruction_reserve_tokens=640,
            chunk_size_chars=800,
            chunk_overlap_chars=100,
            max_context_splits=3,
        )

    def test_splits_long_text_with_overlap_and_without_losing_coverage(self):
        text = "alpha beta gamma delta " * 120
        chunks = split_text(text, chunk_size_chars=300, overlap_chars=40)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 300 for chunk in chunks))
        rebuilt = chunks[0]
        for index in range(len(chunks) - 1):
            self.assertEqual(chunks[index][-40:], chunks[index + 1][:40])
            rebuilt += chunks[index + 1][40:]
        self.assertEqual(rebuilt, text)

    def test_empty_and_image_only_pdfs_report_no_extractable_text(self):
        empty_pdf = PDFSource("empty.pdf", make_pdf_bytes())
        with self.assertRaises(NoExtractableTextError):
            analyze_knowledge([empty_pdf], "Explain the source", FakeClient(), config=self.config)

        image_only = PDFSource("scan.pdf", b"image-only-pdf")
        with patch(
            "knowledge_intelligence.PdfReader",
            return_value=FakeReader([None, None]),
        ):
            with self.assertRaisesRegex(NoExtractableTextError, "OCR"):
                analyze_knowledge(
                    [image_only],
                    "Explain the source",
                    FakeClient(),
                    config=self.config,
                )

    def test_small_real_pdf_is_extracted_and_keeps_page_citations(self):
        source = PDFSource(
            "small.pdf",
            make_text_pdf("Water freezes at zero degrees Celsius under standard pressure."),
        )
        client = FakeClient()

        report = analyze_knowledge(
            [source],
            "Explain the source fact",
            client,
            config=self.config,
        )

        chunk_prompt = next(
            call[-1]["content"]
            for call in client.calls
            if "SOURCE EXCERPT:" in call[-1]["content"]
        )
        self.assertIn("small.pdf, page 1", chunk_prompt)
        self.assertIn("Water freezes at zero degrees Celsius", chunk_prompt)
        self.assertIn("small.pdf, p. 1", report)

    def test_multiple_uploads_keep_filename_page_and_unique_chunk_ids(self):
        source_a = PDFSource("same-name.pdf", b"source-a")
        source_b = PDFSource("same-name.pdf", b"source-b")
        pages = {
            b"source-a": ["first page text", "second page text"],
            b"source-b": ["third page text"],
        }
        client = FakeClient()

        with patch(
            "knowledge_intelligence.PdfReader",
            side_effect=lambda stream, strict=False: FakeReader(pages[stream.getvalue()]),
        ):
            report = analyze_knowledge(
                [source_a, source_b],
                "Explain both documents",
                client,
                config=self.config,
            )

        chunk_requests = [
            call[-1]["content"]
            for call in client.calls
            if "SOURCE EXCERPT:" in call[-1]["content"]
        ]
        self.assertIn("same-name.pdf, page 1, chunk doc-001-p0001-c001", chunk_requests[0])
        self.assertIn("same-name.pdf, page 2, chunk doc-001-p0002-c001", chunk_requests[1])
        self.assertIn("same-name.pdf, page 1, chunk doc-002-p0001-c001", chunk_requests[2])
        self.assertIn("## Executive Summary", report)
        self.assertIn("same-name.pdf, p. 2", report)

    def test_large_text_is_analyzed_as_bounded_chunks_and_retried_on_context_error(self):
        source = PDFSource("long.pdf", b"long-source")
        long_text = "".join(f"<{index:05d}>" for index in range(1000))
        client = FakeClient(context_threshold=500)
        with patch(
            "knowledge_intelligence.PdfReader",
            return_value=FakeReader([long_text]),
        ):
            report = analyze_knowledge(
                [source],
                "Explain the source",
                client,
                config=self.config,
            )

        excerpts = [
            call[-1]["content"].split("SOURCE EXCERPT:\n", 1)[1]
            for call in client.successful_calls
            if "SOURCE EXCERPT:" in call[-1]["content"]
        ]
        self.assertGreater(len(excerpts), 1)
        self.assertTrue(all(len(excerpt) <= 500 for excerpt in excerpts))
        self.assertNotIn(long_text, [excerpt for excerpt in excerpts])
        self.assertTrue(all(
            any(f"<{index:05d}>" in excerpt for excerpt in excerpts)
            for index in range(1000)
        ))
        self.assertIn("## Remaining Uncertainties", report)

    def test_context_error_after_bounded_retries_is_reported(self):
        source = PDFSource("too-large.pdf", b"too-large")
        client = FakeClient(always_context_error=True)
        with patch(
            "knowledge_intelligence.PdfReader",
            return_value=FakeReader(["B" * 650]),
        ):
            with self.assertRaises(ContextLengthError) as raised:
                analyze_knowledge(
                    [source],
                    "Explain this",
                    client,
                    config=self.config,
                )

        self.assertEqual(raised.exception.stage, "chunk_analysis")
        self.assertLessEqual(len(client.calls), 2 ** (self.config.max_context_splits + 1) - 1)

    def test_ollama_connection_error_is_distinct_from_context_error(self):
        class OfflineClient:
            def complete(self, messages, *, temperature=0.2):
                raise ConnectionError("connection refused")

        source = PDFSource("source.pdf", b"source")
        with patch(
            "knowledge_intelligence.PdfReader",
            return_value=FakeReader(["some source text"]),
        ):
            with self.assertRaises(OllamaUnavailableError):
                analyze_knowledge(
                    [source],
                    "Explain this",
                    OfflineClient(),
                    config=self.config,
                )

    def test_findings_without_verifiable_evidence_are_excluded_and_reported(self):
        source = PDFSource("source.pdf", b"source")
        client = FakeClient(return_uncited=True)
        with patch(
            "knowledge_intelligence.PdfReader",
            return_value=FakeReader(["The source says something specific."]),
        ):
            report = analyze_knowledge(
                [source],
                "Explain the source",
                client,
                config=self.config,
            )

        self.assertNotIn("A made-up unsupported claim.", report)
        self.assertIn("candidate finding(s) were excluded", report)

    def test_missing_pdf_fails_before_model_call(self):
        from knowledge_intelligence import DocumentProcessingError

        client = FakeClient()
        with self.assertRaisesRegex(DocumentProcessingError, "at least one PDF"):
            analyze_knowledge([], "Explain this", client, config=self.config)
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
