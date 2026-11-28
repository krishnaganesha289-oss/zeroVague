"""Application-level Knowledge Intelligence for PS-1.

This module sits *after* the original PS-6 workflow. It parses source
documents into pages, asks the existing PS-6 engine to produce a structured
Knowledge Decision Pack, and then deterministically verifies every cited
quote against the page it claims to come from.

It never modifies, replaces, or bypasses ``engine.py``.
"""

from __future__ import annotations

import io
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

MAX_SOURCE_CHARS = 24_000
MIN_QUOTE_CHARS = 12


class KnowledgeSourceError(ValueError):
    """Raised when a source document cannot be read or parsed."""


class KnowledgeGenerationError(RuntimeError):
    """Raised when PS-6 cannot generate the requested knowledge pack."""


@dataclass(frozen=True)
class SourcePage:
    document: str
    page: int
    text: str


@dataclass(frozen=True)
class SourceDocument:
    name: str
    pages: tuple[SourcePage, ...]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def text(self) -> str:
        return "\n\n".join(
            f"[Page {page.page}]\n{page.text}" for page in self.pages
        )


_PAGE_MARKER = re.compile(
    r"^[ \t]*(?:-{2,}[ \t]*)?[\[(]?(?:page|p\.)[ \t]*([0-9]{1,4})[\])]?"
    r"[ \t]*(?:-{2,})?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def _clean_page_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def parse_source_document(name: str, content: str) -> SourceDocument:
    """Split one text source into page-addressable units.

    Page boundaries are recognised from form feeds (``\\f``), from lines such
    as ``--- Page 2 ---``, ``[Page 3]``, or ``p. 4``. Text without markers is
    treated as a single page, which keeps page citations honest rather than
    inventing pagination.
    """

    display_name = Path(name).name or "source"
    content = (content or "").replace("\r\n", "\n").replace("\r", "\n")

    if "\f" in content:
        raw_pages = content.split("\f")
        pages = []
        for index, raw in enumerate(raw_pages, start=1):
            text = _clean_page_text(raw)
            if text or len(raw_pages) == 1:
                pages.append(SourcePage(display_name, index, text))
        if pages:
            return SourceDocument(display_name, tuple(pages))

    matches = list(_PAGE_MARKER.finditer(content))
    if matches:
        pages = []
        cursor = 0
        current_page = 1
        for match in matches:
            text = _clean_page_text(content[cursor : match.start()])
            if text:
                pages.append(SourcePage(display_name, current_page, text))
            current_page = max(1, int(match.group(1)))
            cursor = match.end()
        tail = _clean_page_text(content[cursor:])
        if tail:
            pages.append(SourcePage(display_name, current_page, tail))
        if pages:
            return SourceDocument(display_name, tuple(pages))

    return SourceDocument(
        display_name,
        (SourcePage(display_name, 1, _clean_page_text(content)),),
    )


def parse_source_bytes(name: str, data: bytes) -> SourceDocument:
    """Parse an uploaded text or PDF source.

    PDF support is optional: it uses ``pypdf`` when installed. Text and
    Markdown are always supported.
    """

    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise KnowledgeSourceError(
                "PDF sources require the optional 'pypdf' package. "
                "Install it with 'pip install pypdf', or upload text/Markdown."
            ) from exc

        try:
            reader = PdfReader(io.BytesIO(data))
            pages = tuple(
                SourcePage(
                    Path(name).name or "source.pdf",
                    index,
                    _clean_page_text(page.extract_text() or ""),
                )
                for index, page in enumerate(reader.pages, start=1)
            )
        except Exception as exc:
            raise KnowledgeSourceError(f"Could not read the PDF source: {exc}") from exc
        if not pages or not any(page.text for page in pages):
            raise KnowledgeSourceError("The PDF contains no extractable text.")
        return SourceDocument(Path(name).name or "source.pdf", pages)

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise KnowledgeSourceError(
            "The uploaded source must be UTF-8 text (or a text-based PDF)."
        ) from exc
    return parse_source_document(name, text)


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]{3,}", text.casefold())
        if token not in {"the", "and", "for", "with", "that", "this", "from"}
    }


def _select_pages(
    documents: Sequence[SourceDocument],
    request: str,
    budget: int = MAX_SOURCE_CHARS,
) -> list[SourcePage]:
    pages = [page for document in documents for page in document.pages]
    if sum(len(page.text) for page in pages) <= budget:
        return pages

    request_tokens = _tokens(request)
    ranked = sorted(
        pages,
        key=lambda page: len(request_tokens & _tokens(page.text)),
        reverse=True,
    )
    selected: list[SourcePage] = []
    used = 0
    for page in ranked:
        if used + len(page.text) > budget and selected:
            continue
        selected.append(page)
        used += len(page.text)
    order = {id(page): index for index, page in enumerate(pages)}
    return sorted(selected, key=lambda page: order[id(page)])


def build_knowledge_prompt(
    request: str,
    documents: Sequence[SourceDocument],
    sections: Sequence[str],
) -> str:
    """Build the single PS-6 prompt that requests a structured decision pack."""

    page_blocks = []
    for page in _select_pages(documents, request):
        page_blocks.append(
            f"DOCUMENT: {page.document} | PAGE {page.page}\n{page.text}"
        )
    source_text = "\n\n".join(page_blocks)
    requested = "\n".join(f"- {section}" for section in sections) or "- Executive summary"

    return (
        "You are producing a Knowledge Decision Pack that is grounded only in the "
        "supplied source pages. The user's request has already passed the PS-6 "
        "intent checkpoint. Do not add facts, citations, page numbers, or quotes "
        "that are not present in the source. If the source does not support an "
        "item, put that gap in remaining_uncertainties instead of inventing it.\n\n"
        "Return ONLY one valid JSON object with exactly these fields:\n"
        "{\n"
        '  "decision": "one-sentence answer to the request",\n'
        '  "executive_summary": "string",\n'
        '  "key_claims": [{"claim": "string", "document": "exact document name", '
        '"page": 1, "quote": "exact short quote copied from that page"}],\n'
        '  "key_concepts": [{"name": "string", "explanation": "string"}],\n'
        '  "concept_relationships": ["Concept A -> relationship -> Concept B"],\n'
        '  "important_findings": ["string"],\n'
        '  "research_questions": ["string"],\n'
        '  "plain_language": "string",\n'
        '  "remaining_uncertainties": ["string"],\n'
        '  "recommended_actions": ["string"]\n'
        "}\n\n"
        "Rules:\n"
        "- Every factual claim in decision, executive_summary, important_findings, "
        "and plain_language must also appear as a key_claims entry with an exact quote.\n"
        "- Use the document name and page number exactly as shown in the source blocks.\n"
        "- Do not use markdown fences or add text outside the JSON object.\n"
        "- Keep quotes short (one sentence or less) and copy them verbatim.\n"
        "- If a requested section cannot be supported, leave its array empty and "
        "explain the gap in remaining_uncertainties.\n\n"
        f"Requested sections:\n{requested}\n\n"
        f"User request: {request}\n\n"
        f"Source pages:\n{source_text}"
    )


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Return the first JSON object in a model response, or ``None``."""

    if not isinstance(text, str) or not text.strip():
        return None
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate)
    for attempt in (candidate,):
        try:
            parsed = json.loads(attempt)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
    match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _normalize_evidence(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = text.replace("\u00ad", "").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip().casefold()


def _resolve_document(
    name: str,
    documents: Sequence[SourceDocument],
) -> tuple[SourceDocument | None, str]:
    requested = _normalize_evidence(name)
    for document in documents:
        if _normalize_evidence(document.name) == requested:
            return document, ""
    if len(documents) == 1:
        return documents[0], "The cited document name was not found; checked the sole source."
    return None, "The cited document is not among the supplied sources."


@dataclass
class EvidenceClaim:
    claim: str
    document: str
    page: int | None
    quote: str
    status: str
    reason: str


def validate_claims(
    claims: Iterable[dict[str, Any]],
    documents: Sequence[SourceDocument],
) -> list[EvidenceClaim]:
    """Deterministically verify each cited quote against its cited page."""

    validated: list[EvidenceClaim] = []
    for raw in claims:
        if not isinstance(raw, dict):
            continue
        claim_text = str(raw.get("claim") or "").strip()
        document_name = str(raw.get("document") or "").strip()
        quote = str(raw.get("quote") or "").strip()
        try:
            page_number = int(raw.get("page")) if raw.get("page") is not None else None
        except (TypeError, ValueError):
            page_number = None

        if not claim_text:
            validated.append(
                EvidenceClaim(
                    claim="(missing claim)",
                    document=document_name,
                    page=page_number,
                    quote=quote,
                    status="unverifiable",
                    reason="The claim text is missing.",
                )
            )
            continue

        document, document_note = _resolve_document(document_name, documents)
        if document is None:
            validated.append(
                EvidenceClaim(
                    claim=claim_text,
                    document=document_name,
                    page=page_number,
                    quote=quote,
                    status="unverifiable",
                    reason=document_note,
                )
            )
            continue

        page = next(
            (item for item in document.pages if item.page == page_number),
            None,
        )
        if page is None:
            validated.append(
                EvidenceClaim(
                    claim=claim_text,
                    document=document_name or document.name,
                    page=page_number,
                    quote=quote,
                    status="unverifiable",
                    reason=f"Page {page_number} is not present in {document.name}.",
                )
            )
            continue

        normalized_quote = _normalize_evidence(quote)
        if len(normalized_quote) < MIN_QUOTE_CHARS:
            validated.append(
                EvidenceClaim(
                    claim=claim_text,
                    document=document.name,
                    page=page.page,
                    quote=quote,
                    status="unverifiable",
                    reason="The quote is too short to verify reliably.",
                )
            )
            continue

        if normalized_quote in _normalize_evidence(page.text):
            reason = f"Verified against {document.name}, Page {page.page}."
            status = "supported"
        else:
            reason = f"Quote was not found on {document.name}, Page {page.page}."
            status = "unsupported"
        if document_note:
            reason = f"{reason} {document_note}"
        validated.append(
            EvidenceClaim(
                claim=claim_text,
                document=document.name,
                page=page.page,
                quote=quote,
                status=status,
                reason=reason,
            )
        )
    return validated


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _concept_list(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    concepts = []
    for item in value:
        if isinstance(item, dict):
            name = _text(item.get("name"))
            explanation = _text(item.get("explanation"))
            if name or explanation:
                concepts.append({"name": name or "Concept", "explanation": explanation})
        elif str(item).strip():
            concepts.append({"name": str(item).strip(), "explanation": ""})
    return concepts


@dataclass
class KnowledgeDecisionPack:
    request: str
    confirmed_intent: str
    documents: tuple[SourceDocument, ...]
    sections: tuple[str, ...]
    decision: str
    executive_summary: str
    key_claims: list[EvidenceClaim] = field(default_factory=list)
    key_concepts: list[dict[str, str]] = field(default_factory=list)
    concept_relationships: list[str] = field(default_factory=list)
    important_findings: list[str] = field(default_factory=list)
    research_questions: list[str] = field(default_factory=list)
    plain_language: str = ""
    remaining_uncertainties: list[str] = field(default_factory=list)
    recommended_actions: list[str] = field(default_factory=list)
    evidence_coverage: float = 0.0
    unsupported_claims: int = 0
    unverifiable_claims: int = 0
    generation_note: str = ""
    raw_answer: str = ""

    @property
    def supported_claims(self) -> int:
        return sum(1 for claim in self.key_claims if claim.status == "supported")

    def to_dict(self) -> dict[str, Any]:
        return {
            "request": self.request,
            "confirmed_intent": self.confirmed_intent,
            "sections": list(self.sections),
            "decision": self.decision,
            "executive_summary": self.executive_summary,
            "key_claims": [
                {
                    "claim": claim.claim,
                    "document": claim.document,
                    "page": claim.page,
                    "quote": claim.quote,
                    "status": claim.status,
                    "reason": claim.reason,
                }
                for claim in self.key_claims
            ],
            "key_concepts": self.key_concepts,
            "concept_relationships": self.concept_relationships,
            "important_findings": self.important_findings,
            "research_questions": self.research_questions,
            "plain_language": self.plain_language,
            "remaining_uncertainties": self.remaining_uncertainties,
            "recommended_actions": self.recommended_actions,
            "evidence_coverage": self.evidence_coverage,
            "supported_claims": self.supported_claims,
            "unsupported_claims": self.unsupported_claims,
            "unverifiable_claims": self.unverifiable_claims,
            "generation_note": self.generation_note,
            "documents": [
                {
                    "name": document.name,
                    "page_count": document.page_count,
                    "pages": [
                        {"page": page.page, "characters": len(page.text)}
                        for page in document.pages
                    ],
                }
                for document in self.documents
            ],
        }


def build_knowledge_decision_pack(
    engine: Any,
    request: str,
    documents: Sequence[SourceDocument],
    sections: Sequence[str],
) -> KnowledgeDecisionPack:
    """Use PS-6 for generation, then validate evidence at the application layer."""

    if not documents:
        raise KnowledgeSourceError("At least one source document is required.")

    prompt = build_knowledge_prompt(request, documents, sections)
    result = engine.generate_final_answer(prompt)
    if result.get("ok") != "true":
        raise KnowledgeGenerationError(
            result.get("error") or "PS-6 could not generate the knowledge pack."
        )

    raw_answer = str(result.get("answer") or "").strip()
    payload = extract_json_object(raw_answer)
    generation_note = ""

    if payload is None:
        generation_note = (
            "The model did not return the structured decision-pack JSON; "
            "showing its grounded brief instead. No claims were auto-verified."
        )
        pack = KnowledgeDecisionPack(
            request=request,
            confirmed_intent=request,
            documents=tuple(documents),
            sections=tuple(sections),
            decision="",
            executive_summary=raw_answer,
            generation_note=generation_note,
            raw_answer=raw_answer,
        )
        return pack

    key_claims = validate_claims(payload.get("key_claims") or [], documents)
    total_claims = len(key_claims)
    supported = sum(1 for claim in key_claims if claim.status == "supported")
    unsupported = sum(1 for claim in key_claims if claim.status == "unsupported")
    unverifiable = sum(1 for claim in key_claims if claim.status == "unverifiable")

    return KnowledgeDecisionPack(
        request=request,
        confirmed_intent=request,
        documents=tuple(documents),
        sections=tuple(sections),
        decision=_text(payload.get("decision")),
        executive_summary=_text(payload.get("executive_summary"))
        or _text(payload.get("decision")),
        key_claims=key_claims,
        key_concepts=_concept_list(payload.get("key_concepts")),
        concept_relationships=_string_list(payload.get("concept_relationships")),
        important_findings=_string_list(payload.get("important_findings")),
        research_questions=_string_list(payload.get("research_questions")),
        plain_language=_text(payload.get("plain_language")),
        remaining_uncertainties=_string_list(payload.get("remaining_uncertainties")),
        recommended_actions=_string_list(payload.get("recommended_actions")),
        evidence_coverage=round(supported / total_claims, 2) if total_claims else 0.0,
        unsupported_claims=unsupported,
        unverifiable_claims=unverifiable,
        generation_note=generation_note,
        raw_answer=raw_answer,
    )


def knowledge_pack_to_markdown(pack: KnowledgeDecisionPack) -> str:
    """Export a decision pack without losing its evidence audit trail."""

    lines = [
        "# Knowledge Decision Pack",
        "",
        f"**Request:** {pack.request}",
        f"**Evidence coverage:** {pack.evidence_coverage:.0%} "
        f"({pack.supported_claims}/{len(pack.key_claims)} claims supported)",
        "",
        "## Decision",
        pack.decision or "Not provided.",
        "",
        "## Executive summary",
        pack.executive_summary or "Not provided.",
        "",
        "## Evidence audit",
    ]
    if pack.key_claims:
        lines.extend(
            [
                "| Claim | Source | Page | Status | Quote |",
                "|---|---|---|---|---|",
            ]
        )
        for claim in pack.key_claims:
            quote = claim.quote.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {claim.claim.replace('|', '\\|')} | {claim.document} | "
                f"{claim.page} | **{claim.status}** | {quote} |"
            )
    else:
        lines.append("No citations were returned, so no claims were auto-verified.")

    section_map = {
        "Key concepts": [f"- **{item['name']}**: {item['explanation']}" for item in pack.key_concepts],
        "Concept relationships": [f"- {item}" for item in pack.concept_relationships],
        "Important findings": [f"- {item}" for item in pack.important_findings],
        "Research questions": [f"- {item}" for item in pack.research_questions],
        "Plain-language explanation": [pack.plain_language] if pack.plain_language else [],
        "Remaining uncertainties": [f"- {item}" for item in pack.remaining_uncertainties],
    }
    for section in pack.sections:
        if section in section_map:
            lines.extend(["", f"## {section}", *section_map[section]])

    if pack.recommended_actions:
        lines.extend(["", "## Recommended actions"])
        lines.extend(f"- {item}" for item in pack.recommended_actions)
    if pack.generation_note:
        lines.extend(["", "## Generation note", pack.generation_note])
    lines.extend(["", "## Source map"])
    for document in pack.documents:
        lines.append(f"- {document.name} ({document.page_count} pages)")
    return "\n".join(lines).strip() + "\n"
