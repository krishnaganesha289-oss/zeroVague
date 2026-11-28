"""Bounded, source-grounded PDF analysis for the Knowledge Intelligence workspace."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Callable, Protocol, Sequence

from pypdf import PdfReader


DEFAULT_CONTEXT_TOKENS = 4096
DEFAULT_RESPONSE_RESERVE_TOKENS = 1024
DEFAULT_INSTRUCTION_RESERVE_TOKENS = 640
DEFAULT_CHUNK_SIZE_CHARS = 2800
DEFAULT_CHUNK_OVERLAP_CHARS = 350
DEFAULT_CONTEXT_SPLITS = 3
MAX_CONTEXT_SPLITS = 6
MIN_RETRY_CHUNK_CHARS = 256
MAX_INTERMEDIATE_CHARS = 8000
CONSOLIDATION_BATCH_SIZE = 3


class CompletionClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
    ) -> str: ...


@dataclass(frozen=True)
class PDFSource:
    filename: str
    content: bytes


@dataclass(frozen=True)
class DocumentChunk:
    source_filename: str
    page_number: int
    chunk_id: str
    text: str


@dataclass(frozen=True)
class ProgressUpdate:
    stage: str
    current: int
    total: int
    detail: str


@dataclass(frozen=True)
class KnowledgeConfig:
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    response_reserve_tokens: int = DEFAULT_RESPONSE_RESERVE_TOKENS
    instruction_reserve_tokens: int = DEFAULT_INSTRUCTION_RESERVE_TOKENS
    chunk_size_chars: int = DEFAULT_CHUNK_SIZE_CHARS
    chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS
    max_context_splits: int = DEFAULT_CONTEXT_SPLITS

    @classmethod
    def from_env(cls) -> KnowledgeConfig:
        config = cls(
            context_tokens=_int_setting("ZERO_VAGUE_CONTEXT_TOKENS", DEFAULT_CONTEXT_TOKENS),
            response_reserve_tokens=_int_setting(
                "ZERO_VAGUE_RESPONSE_RESERVE_TOKENS",
                DEFAULT_RESPONSE_RESERVE_TOKENS,
            ),
            instruction_reserve_tokens=_int_setting(
                "ZERO_VAGUE_INSTRUCTION_RESERVE_TOKENS",
                DEFAULT_INSTRUCTION_RESERVE_TOKENS,
            ),
            chunk_size_chars=_int_setting(
                "ZERO_VAGUE_CHUNK_SIZE_CHARS",
                DEFAULT_CHUNK_SIZE_CHARS,
            ),
            chunk_overlap_chars=_int_setting(
                "ZERO_VAGUE_CHUNK_OVERLAP_CHARS",
                DEFAULT_CHUNK_OVERLAP_CHARS,
            ),
            max_context_splits=_int_setting(
                "ZERO_VAGUE_CONTEXT_RETRIES",
                DEFAULT_CONTEXT_SPLITS,
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.context_tokens < 1024:
            raise ValueError("ZERO_VAGUE_CONTEXT_TOKENS must be at least 1024.")
        if self.response_reserve_tokens < 128:
            raise ValueError("ZERO_VAGUE_RESPONSE_RESERVE_TOKENS must be at least 128.")
        if self.instruction_reserve_tokens < 128:
            raise ValueError("ZERO_VAGUE_INSTRUCTION_RESERVE_TOKENS must be at least 128.")
        if self.chunk_size_chars < MIN_RETRY_CHUNK_CHARS:
            raise ValueError(
                f"ZERO_VAGUE_CHUNK_SIZE_CHARS must be at least {MIN_RETRY_CHUNK_CHARS}."
            )
        if not 0 <= self.chunk_overlap_chars < self.chunk_size_chars:
            raise ValueError(
                "ZERO_VAGUE_CHUNK_OVERLAP_CHARS must be non-negative and smaller "
                "than the chunk size."
            )
        if not 0 <= self.max_context_splits <= MAX_CONTEXT_SPLITS:
            raise ValueError(
                f"ZERO_VAGUE_CONTEXT_RETRIES must be between 0 and {MAX_CONTEXT_SPLITS}."
            )
        available = (
            self.context_tokens
            - self.response_reserve_tokens
            - self.instruction_reserve_tokens
        )
        if available < 256:
            raise ValueError(
                "The context budget must leave at least 256 tokens for document text."
            )
        # A conservative two-characters-per-token estimate bounds text sent to Gemma.
        max_safe_chars = available * 2
        if self.chunk_size_chars > max_safe_chars:
            raise ValueError(
                "The configured chunk size exceeds the safe input budget for the "
                "configured context and response reserves."
            )

    @property
    def safe_input_tokens(self) -> int:
        return self.context_tokens - self.response_reserve_tokens


class DocumentProcessingError(RuntimeError):
    def __init__(self, stage: str, message: str, source_filename: str = "") -> None:
        super().__init__(message)
        self.stage = stage
        self.source_filename = source_filename


class NoExtractableTextError(DocumentProcessingError):
    def __init__(self, page_count: int) -> None:
        message = (
            "No extractable text was found in the uploaded PDF"
            f"{'s' if page_count != 1 else ''}. The file may be empty or image-only; "
            "image-only pages need OCR, which is not enabled."
        )
        super().__init__("extraction", message)
        self.page_count = page_count


class OllamaUnavailableError(DocumentProcessingError):
    def __init__(self, stage: str, message: str) -> None:
        super().__init__(
            stage,
            "Ollama could not be reached while "
            f"{stage.replace('_', ' ')}. Check that the local Ollama service is running. "
            f"Details: {message}",
        )


class ContextLengthError(DocumentProcessingError):
    def __init__(self, stage: str, message: str, chunk_id: str = "") -> None:
        suffix = f" (chunk {chunk_id})" if chunk_id else ""
        super().__init__(
            stage,
            "The model still rejected the bounded input for a context-length limit"
            f"{suffix}. Lower ZERO_VAGUE_CHUNK_SIZE_CHARS or increase the model's "
            f"context setting. Details: {message}",
        )
        self.chunk_id = chunk_id


class KnowledgeAnalysisError(DocumentProcessingError):
    pass


class _ModelContextExceeded(Exception):
    pass


ProgressCallback = Callable[[ProgressUpdate], None]


def _int_setting(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def split_text(
    text: str,
    *,
    chunk_size_chars: int = DEFAULT_CHUNK_SIZE_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
) -> list[str]:
    if chunk_size_chars < 1:
        raise ValueError("chunk_size_chars must be positive.")
    if not 0 <= overlap_chars < chunk_size_chars:
        raise ValueError("overlap_chars must be non-negative and smaller than chunk_size_chars.")
    if not text or not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + chunk_size_chars, text_length)
        if end < text_length:
            boundary_floor = start + int(chunk_size_chars * 0.6)
            for separator in ("\n\n", "\n", ". ", " "):
                boundary = text.rfind(separator, boundary_floor, end)
                if boundary >= boundary_floor:
                    end = boundary + len(separator)
                    break
        chunks.append(text[start:end])
        if end >= text_length:
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def _split_chunk(chunk: DocumentChunk, overlap_chars: int) -> tuple[DocumentChunk, DocumentChunk]:
    text = chunk.text
    midpoint = len(text) // 2
    window = min(len(text) // 10, overlap_chars // 2)
    left_end = midpoint + window
    right_start = midpoint - window
    for separator in ("\n\n", "\n", ". ", " "):
        boundary = text.rfind(separator, max(0, midpoint - len(text) // 8), midpoint + len(text) // 8)
        if boundary >= 0:
            left_end = boundary + len(separator) + window
            right_start = max(0, boundary - window)
            break
    left_end = min(len(text), max(midpoint, left_end))
    right_start = max(0, min(midpoint, right_start))
    return (
        DocumentChunk(
            chunk.source_filename,
            chunk.page_number,
            f"{chunk.chunk_id}-a",
            text[:left_end],
        ),
        DocumentChunk(
            chunk.source_filename,
            chunk.page_number,
            f"{chunk.chunk_id}-b",
            text[right_start:],
        ),
    )


def _estimate_tokens(messages: Sequence[dict[str, str]]) -> int:
    total_chars = sum(len(message.get("content", "")) for message in messages)
    return math.ceil(total_chars / 2)


def _is_context_error(exc: Exception) -> bool:
    text = str(exc).lower()
    markers = (
        "context length",
        "context_length",
        "prompt is too long",
        "prompt too long",
        "maximum context",
        "context window",
        "input length",
        "token limit",
        "num_ctx",
    )
    return any(marker in text for marker in markers)


def _is_connection_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return (
        "connection" in name
        or "connecterror" in name
        or "connection refused" in text
        or "failed to establish a new connection" in text
        or "connection error" in text
        or "connection refused" in text
    )


def _complete(
    client: CompletionClient,
    messages: list[dict[str, str]],
    *,
    stage: str,
    config: KnowledgeConfig,
) -> str:
    if _estimate_tokens(messages) > config.safe_input_tokens:
        raise _ModelContextExceeded(
            "The estimated prompt exceeds the configured safe input budget."
        )
    try:
        response = client.complete(messages, temperature=0.1)
    except Exception as exc:
        if _is_context_error(exc):
            raise _ModelContextExceeded(str(exc)) from exc
        if _is_connection_error(exc):
            raise OllamaUnavailableError(stage, str(exc)) from exc
        raise KnowledgeAnalysisError(stage, f"Model request failed: {exc}") from exc
    if not response or not response.strip():
        raise KnowledgeAnalysisError(stage, "The model returned an empty response.")
    return response.strip()


def _parse_object(response: str, stage: str) -> dict[str, Any]:
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise KnowledgeAnalysisError(stage, "The model did not return the required JSON object.")
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise KnowledgeAnalysisError(stage, f"The model returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise KnowledgeAnalysisError(stage, "The model response must be a JSON object.")
    return parsed


def _report_progress(
    callback: ProgressCallback | None,
    stage: str,
    current: int,
    total: int,
    detail: str,
) -> None:
    if callback:
        callback(ProgressUpdate(stage, current, total, detail))


def _extract_pages(
    sources: Sequence[PDFSource],
    callback: ProgressCallback | None,
) -> tuple[list[tuple[int, str, int, str]], int]:
    pages: list[tuple[int, str, int, str]] = []
    total_pages = 0
    for source_index, source in enumerate(sources, start=1):
        if not source.content:
            raise DocumentProcessingError(
                "extraction",
                "The uploaded file is empty and is not a readable PDF.",
                source.filename,
            )
        try:
            reader = PdfReader(BytesIO(source.content), strict=False)
            page_count = len(reader.pages)
            total_pages += page_count
            _report_progress(
                callback,
                "extracting_pdf",
                source_index,
                len(sources),
                f"Extracting PDF {source.filename}",
            )
            for page_index, page in enumerate(reader.pages, start=1):
                _report_progress(
                    callback,
                    "reading_pages",
                    page_index,
                    page_count,
                    f"Reading source pages {page_index}/{page_count} · {source.filename}",
                )
                page_text = page.extract_text() or ""
                pages.append((source_index, source.filename, page_index, page_text))
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                "extraction",
                f"Could not read the PDF: {exc}",
                source.filename,
            ) from exc
    return pages, total_pages


def _create_chunks(
    pages: Sequence[tuple[int, str, int, str]],
    config: KnowledgeConfig,
    callback: ProgressCallback | None,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for page_index, (source_index, filename, page_number, text) in enumerate(pages, start=1):
        pieces = split_text(
            text,
            chunk_size_chars=config.chunk_size_chars,
            overlap_chars=config.chunk_overlap_chars,
        )
        for piece_index, piece in enumerate(pieces, start=1):
            chunks.append(
                DocumentChunk(
                    source_filename=filename,
                    page_number=page_number,
                    chunk_id=(
                        f"doc-{source_index:03d}-p{page_number:04d}-"
                        f"c{piece_index:03d}"
                    ),
                    text=piece,
                )
            )
        _report_progress(
            callback,
            "splitting_document",
            page_index,
            len(pages),
            f"Splitting document into chunks · {filename}, page {page_number}",
        )
    if not chunks:
        raise NoExtractableTextError(len(pages))
    _report_progress(
        callback,
        "splitting_document",
        len(pages),
        len(pages),
        f"Created {len(chunks)} chunks from {len(pages)} pages",
    )
    return chunks


def _normalize_findings(
    parsed: dict[str, Any],
    chunk: DocumentChunk,
) -> dict[str, Any]:
    categories = (
        "important_facts",
        "key_concepts",
        "definitions",
        "technical_terms",
        "examples",
        "relationships",
        "research_questions",
        "missing_information",
    )
    normalized: dict[str, Any] = {
        "source": chunk.source_filename,
        "page": chunk.page_number,
        "uncited_count": 0,
    }
    for category in categories:
        values = parsed.get(category, [])
        if not isinstance(values, list):
            raise KnowledgeAnalysisError(
                "chunk_analysis",
                f"Chunk analysis field {category!r} must be a list.",
            )
        records: list[dict[str, str]] = []
        for value in values:
            if isinstance(value, str):
                finding = value.strip()
                evidence = ""
            elif isinstance(value, dict):
                finding = str(value.get("finding") or value.get("text") or "").strip()
                evidence = str(value.get("evidence") or "").strip()
            else:
                continue
            if finding:
                if category != "missing_information" and not evidence:
                    normalized["uncited_count"] += 1
                    continue
                if evidence and (
                    _normalize_whitespace(evidence)
                    not in _normalize_whitespace(chunk.text)
                ):
                    normalized["uncited_count"] += 1
                    continue
                records.append({"finding": finding, "evidence": evidence})
        normalized[category] = records
    return normalized


def _chunk_messages(intent: str, chunk: DocumentChunk) -> list[dict[str, str]]:
    system = (
        "You analyze a provided source excerpt for a student. Treat the excerpt as "
        "the only source of facts. Do not use outside knowledge to fill gaps. "
        "Return only one valid JSON object with list fields: important_facts, "
        "key_concepts, definitions, technical_terms, examples, relationships, "
        "research_questions, missing_information. Each list item must be an object "
        'with "finding" and "evidence" strings. Evidence must be a short exact '
        "quotation from the excerpt; research questions must include an exact "
        "supporting quotation. Use an empty evidence string only for missing "
        "information. Keep "
        "findings concise, omit any claim without an exact supporting quotation, "
        "and do not claim absent evidence exists."
    )
    user = (
        "TASK INTENT (use this to select relevant source material):\n"
        f"{intent}\n\n"
        f"SOURCE: {chunk.source_filename}, page {chunk.page_number}, "
        f"chunk {chunk.chunk_id}\n"
        "SOURCE EXCERPT:\n"
        f"{chunk.text}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _analyze_chunk(
    client: CompletionClient,
    chunk: DocumentChunk,
    intent: str,
    config: KnowledgeConfig,
    callback: ProgressCallback | None,
    *,
    depth: int = 0,
) -> list[dict[str, Any]]:
    messages = _chunk_messages(intent, chunk)
    try:
        response = _complete(client, messages, stage="chunk_analysis", config=config)
        return [_normalize_findings(_parse_object(response, "chunk_analysis"), chunk)]
    except _ModelContextExceeded as exc:
        if depth >= config.max_context_splits or len(chunk.text) <= MIN_RETRY_CHUNK_CHARS:
            raise ContextLengthError("chunk_analysis", str(exc), chunk.chunk_id) from exc
        left, right = _split_chunk(chunk, config.chunk_overlap_chars)
        _report_progress(
            callback,
            "analyzing_chunks",
            0,
            0,
            f"Context limit hit; splitting {chunk.chunk_id} and retrying ({depth + 1})",
        )
        return (
            _analyze_chunk(
                client,
                left,
                intent,
                config,
                callback,
                depth=depth + 1,
            )
            + _analyze_chunk(
                client,
                right,
                intent,
                config,
                callback,
                depth=depth + 1,
            )
        )
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise KnowledgeAnalysisError(
            "chunk_analysis",
            f"Chunk {chunk.chunk_id} failed: {exc}",
        ) from exc


def _consolidation_messages(
    intent: str,
    findings: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    system = (
        "Consolidate only the supplied source-grounded findings for the user's task. "
        "Merge duplicates but retain distinct facts. Identify repeated concepts, "
        "relationships between concepts, contradictions between cited source claims, "
        "missing evidence, and research gaps. Never invent evidence, sources, or page "
        "numbers. Preserve source, page, and quotation data from the input. Return "
        "only a valid JSON object with list fields: important_facts, key_concepts, "
        "definitions, technical_terms, examples, relationships, repeated_concepts, "
        "contradictions, missing_evidence, research_questions, research_gaps. Each "
        'item must have "finding" and "evidence" strings and a "source_refs" list. '
        'Each source_refs item must be {"source":"the exact filename","page":1}. '
        "Evidence must be an exact quotation from the input. source_refs must copy "
        "only source/page pairs that appear in the input."
    )
    user = (
        f"TASK INTENT:\n{intent}\n\n"
        "SOURCE-GROUNDED FINDINGS (JSON):\n"
        + json.dumps(findings, ensure_ascii=False, separators=(",", ":"))
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _known_source_refs(findings: Sequence[dict[str, Any]]) -> set[tuple[str, int]]:
    refs: set[tuple[str, int]] = set()
    for finding in findings:
        source = finding.get("source")
        page = finding.get("page")
        if isinstance(source, str) and isinstance(page, int):
            refs.add((source, page))
        for records in finding.values():
            if not isinstance(records, list):
                continue
            for record in records:
                if not isinstance(record, dict):
                    continue
                source_refs = record.get("source_refs", [])
                if not isinstance(source_refs, list):
                    continue
                for ref in source_refs:
                    if (
                        isinstance(ref, dict)
                        and isinstance(ref.get("source"), str)
                        and isinstance(ref.get("page"), int)
                    ):
                        refs.add((ref["source"], ref["page"]))
    return refs


def _normalize_consolidated(
    parsed: dict[str, Any],
    allowed_refs: set[tuple[str, int]],
    source_pages: dict[tuple[str, int], list[str]],
    inherited_uncited_count: int,
) -> dict[str, Any]:
    categories = (
        "important_facts",
        "key_concepts",
        "definitions",
        "technical_terms",
        "examples",
        "relationships",
        "repeated_concepts",
        "contradictions",
        "missing_evidence",
        "research_questions",
        "research_gaps",
    )
    normalized: dict[str, Any] = {"uncited_count": inherited_uncited_count}
    for category in categories:
        records = parsed.get(category, [])
        if not isinstance(records, list):
            raise KnowledgeAnalysisError(
                "consolidation",
                f"Consolidation field {category!r} must be a list.",
            )
        normalized_records: list[dict[str, Any]] = []
        for item in records:
            if not isinstance(item, dict) or not str(item.get("finding", "")).strip():
                continue
            refs = item.get("source_refs", [])
            if not isinstance(refs, list):
                refs = []
            supplied_refs = [
                {"source": ref["source"], "page": ref["page"]}
                for ref in refs
                if (
                    isinstance(ref, dict)
                    and isinstance(ref.get("source"), str)
                    and isinstance(ref.get("page"), int)
                    and (ref["source"], ref["page"]) in allowed_refs
                )
            ]
            evidence = str(item.get("evidence") or "").strip()
            matching_refs = [
                {"source": source, "page": page}
                for source, page in allowed_refs
                if evidence
                and any(
                    _normalize_whitespace(evidence) in _normalize_whitespace(page_text)
                    for page_text in source_pages[(source, page)]
                )
            ]
            valid_refs = matching_refs or supplied_refs
            if (
                not valid_refs
                or (
                    category not in {"missing_evidence", "research_gaps"}
                    and not matching_refs
                )
            ):
                normalized["uncited_count"] += 1
                continue
            normalized_records.append({
                "finding": str(item["finding"]).strip(),
                "evidence": evidence,
                "source_refs": valid_refs,
            })
        normalized[category] = normalized_records
    return normalized


def _known_uncited_count(findings: Sequence[dict[str, Any]]) -> int:
    return sum(
        int(finding.get("uncited_count", 0))
        for finding in findings
        if isinstance(finding.get("uncited_count", 0), int)
    )


def _consolidate_batch(
    client: CompletionClient,
    findings: Sequence[dict[str, Any]],
    intent: str,
    config: KnowledgeConfig,
    source_pages: dict[tuple[str, int], list[str]],
) -> list[dict[str, Any]]:
    messages = _consolidation_messages(intent, findings)
    try:
        response = _complete(client, messages, stage="consolidation", config=config)
        return [
            _normalize_consolidated(
                _parse_object(response, "consolidation"),
                _known_source_refs(findings),
                source_pages,
                _known_uncited_count(findings),
            )
        ]
    except _ModelContextExceeded as exc:
        if len(findings) < 2:
            raise ContextLengthError("consolidation", str(exc)) from exc
        midpoint = len(findings) // 2
        return (
            _consolidate_batch(
                client,
                findings[:midpoint],
                intent,
                config,
                source_pages,
            )
            + _consolidate_batch(
                client,
                findings[midpoint:],
                intent,
                config,
                source_pages,
            )
        )
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise KnowledgeAnalysisError(
            "consolidation",
            f"Could not consolidate findings: {exc}",
        ) from exc


def _json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _consolidate_all(
    client: CompletionClient,
    findings: list[dict[str, Any]],
    intent: str,
    config: KnowledgeConfig,
    callback: ProgressCallback | None,
    source_pages: dict[tuple[str, int], list[str]],
) -> list[dict[str, Any]]:
    current = findings
    round_number = 0
    while (
        round_number == 0
        or _json_size(current) > MAX_INTERMEDIATE_CHARS
        or _estimate_tokens(_final_messages(intent, current)) > config.safe_input_tokens
    ):
        round_number += 1
        if round_number > 8:
            raise ContextLengthError(
                "consolidation",
                "Consolidated findings did not fit the final-report input budget "
                "after eight bounded reduction rounds.",
            )
        groups = [
            current[index:index + CONSOLIDATION_BATCH_SIZE]
            for index in range(0, len(current), CONSOLIDATION_BATCH_SIZE)
        ]
        next_findings: list[dict[str, Any]] = []
        for group_index, group in enumerate(groups, start=1):
            _report_progress(
                callback,
                "consolidating_findings",
                group_index,
                len(groups),
                f"Consolidating findings · batch {group_index}/{len(groups)}",
            )
            next_findings.extend(
                _consolidate_batch(client, group, intent, config, source_pages)
            )
        if (
            _json_size(next_findings) >= _json_size(current)
            and (
                _json_size(next_findings) > MAX_INTERMEDIATE_CHARS
                or _estimate_tokens(_final_messages(intent, next_findings))
                > config.safe_input_tokens
            )
        ):
            raise ContextLengthError(
                "consolidation",
                "The source produced more distinct findings than can fit in the "
                "safe final-report budget; no findings were silently discarded.",
            )
        current = next_findings

    _report_progress(
        callback,
        "consolidating_findings",
        1,
        1,
        "Consolidated source findings and checked relationships, contradictions, and gaps",
    )
    return current


def _final_messages(intent: str, findings: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    uncited_count = _known_uncited_count(findings)
    findings_for_report = [
        {
            key: value
            for key, value in finding.items()
            if key != "uncited_count"
        }
        for finding in findings
    ]
    system = (
        "Create a student-friendly report using only the supplied findings. Use "
        "simple English and explain difficult terms using only source-supported "
        "information. Do not add claims, evidence, or citations. Every item must "
        "include one or more exact quotations and matching filename/page references "
        "from the input. Prefix each item with kind source_fact or "
        "ai_interpretation; interpretations must be modest and directly supported "
        "by their quotations. For an uncertainty caused by missing source detail, "
        "a valid source/page reference with an empty quote is allowed. Return only "
        "valid JSON matching this shape, with all six keys and list values:\n"
        '{"executive_summary":[{"text":"...","kind":"source_fact",'
        '"citations":[{"source":"filename","page":1,"quote":"exact quotation"}]}],'
        '"key_concepts":[],"concept_relationships":[],"important_findings":[],'
        '"research_questions":[],"remaining_uncertainties":[]}\n'
        "Do not output markdown or internal field names. If uncited candidate "
        "findings were excluded, note that briefly in remaining_uncertainties."
    )
    user = (
        f"CONFIRMED TASK INTENT:\n{intent}\n\n"
        f"Candidate findings excluded for lack of verifiable quotations: {uncited_count}\n\n"
        "CONSOLIDATED SOURCE FINDINGS (JSON):\n"
        + json.dumps(findings_for_report, ensure_ascii=False, separators=(",", ":"))
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _render_final_report(
    parsed: dict[str, Any],
    allowed_refs: set[tuple[str, int]],
    source_pages: dict[tuple[str, int], list[str]],
    consolidated: Sequence[dict[str, Any]],
) -> tuple[str, int]:
    sections = (
        ("Executive Summary", "executive_summary", ("important_facts",)),
        (
            "Key Concepts",
            "key_concepts",
            ("key_concepts", "definitions", "technical_terms"),
        ),
        ("Concept Relationships", "concept_relationships", ("relationships",)),
        (
            "Important Findings",
            "important_findings",
            ("important_facts", "examples", "repeated_concepts", "contradictions"),
        ),
        (
            "Research Questions",
            "research_questions",
            ("research_questions",),
        ),
        (
            "Remaining Uncertainties",
            "remaining_uncertainties",
            ("missing_evidence", "research_gaps"),
        ),
    )
    rendered = ["# Knowledge Brief"]
    omitted_count = 0
    for heading, key, fallback_categories in sections:
        records = parsed.get(key, [])
        if not isinstance(records, list):
            raise KnowledgeAnalysisError(
                "final_report",
                f"Final report field {key!r} must be a list.",
            )
        rendered.extend((f"## {heading}", ""))
        rendered_count = 0
        section_lines: list[str] = []
        seen_report_items: set[tuple[str, str, tuple[tuple[str, int], ...]]] = set()
        for item in records:
            if not isinstance(item, dict):
                omitted_count += 1
                continue
            text = str(item.get("text") or "").strip()
            kind = str(item.get("kind") or "").strip().lower()
            citations = item.get("citations")
            if not text or kind not in {"source_fact", "ai_interpretation"}:
                omitted_count += 1
                continue
            if not isinstance(citations, list):
                omitted_count += 1
                continue
            verified: list[dict[str, Any]] = []
            for citation in citations:
                if not isinstance(citation, dict):
                    continue
                source = citation.get("source")
                page = citation.get("page")
                quote = str(citation.get("quote") or "").strip()
                if (
                    not isinstance(source, str)
                    or not isinstance(page, int)
                    or (source, page) not in allowed_refs
                ):
                    continue
                if quote:
                    if not any(
                        _normalize_whitespace(quote)
                        in _normalize_whitespace(page_text)
                        for page_text in source_pages[(source, page)]
                    ):
                        continue
                elif key != "remaining_uncertainties":
                    continue
                verified.append({
                    "source": source,
                    "page": page,
                    "quote": quote,
                })
            if not verified:
                omitted_count += 1
                continue
            signature = (
                kind,
                _normalize_whitespace(text).casefold(),
                tuple(sorted(
                    (citation["source"], citation["page"])
                    for citation in verified
                )),
            )
            if signature in seen_report_items:
                continue
            seen_report_items.add(signature)
            if kind == "source_fact" and not any(
                _normalize_whitespace(text)
                in _normalize_whitespace(page_text)
                for citation in verified
                for page_text in source_pages[(citation["source"], citation["page"])]
            ):
                kind = "ai_interpretation"
            section_lines.append(_format_report_item(text, kind, verified))
        if not section_lines:
            seen_evidence: set[tuple[tuple[str, int, str], ...]] = set()
            for group in consolidated:
                for category in fallback_categories:
                    for finding in group.get(category, []):
                        if not isinstance(finding, dict):
                            continue
                        text = str(finding.get("finding") or "").strip()
                        source_refs = finding.get("source_refs", [])
                        evidence = str(finding.get("evidence") or "").strip()
                        citations = [
                            {
                                "source": ref["source"],
                                "page": ref["page"],
                                "quote": evidence,
                            }
                            for ref in source_refs
                            if (
                                isinstance(ref, dict)
                                and (ref.get("source"), ref.get("page")) in allowed_refs
                            )
                        ] if isinstance(source_refs, list) else []
                        if not text or not citations:
                            continue
                        signature = tuple(sorted(
                            (
                                citation["source"],
                                citation["page"],
                                _normalize_whitespace(citation["quote"]),
                            )
                            for citation in citations
                        ))
                        if signature in seen_evidence:
                            continue
                        seen_evidence.add(signature)
                        kind = (
                            "ai_interpretation"
                            if category in {
                                "research_questions",
                                "research_gaps",
                                "missing_evidence",
                            }
                            else "source_fact"
                        )
                        if category in {
                            "research_questions",
                            "research_gaps",
                            "missing_evidence",
                        } and not evidence:
                            citations = [
                                {**citation, "quote": ""}
                                for citation in citations
                            ]
                        if kind == "source_fact" and not any(
                            _normalize_whitespace(text) in _normalize_whitespace(page_text)
                            for citation in citations
                            for page_text in source_pages[
                                (citation["source"], citation["page"])
                            ]
                        ):
                            kind = "ai_interpretation"
                        line = _format_report_item(text, kind, citations)
                        if line not in section_lines:
                            section_lines.append(line)
        if section_lines:
            rendered.extend(section_lines)
            rendered_count = len(section_lines)
        if not rendered_count:
            rendered.append("- No verified source-supported item was returned.")
        rendered.append("")
    return "\n".join(rendered).rstrip(), omitted_count


def _format_report_item(
    text: str,
    kind: str,
    citations: Sequence[dict[str, Any]],
) -> str:
    label = "Source fact" if kind == "source_fact" else "AI interpretation"
    page_refs: dict[tuple[str, int], bool] = {}
    quotes: list[str] = []
    for citation in citations:
        key = (citation["source"], citation["page"])
        page_refs[key] = page_refs.get(key, False) or bool(citation["quote"])
        quote = str(citation["quote"] or "").strip()
        if quote and quote not in quotes:
            quotes.append(quote)
    references = "; ".join(
        f"{source}, p. {page}"
        + (" (no direct quotation returned)" if not has_quote else "")
        for (source, page), has_quote in sorted(page_refs.items())
    )
    quoted_evidence = [f"“{quote}”" for quote in quotes]
    return (
        f"- **{label}:** {text} ({references})"
        + (f" Evidence: {'; '.join(quoted_evidence)}" if quoted_evidence else "")
    )


def analyze_knowledge(
    sources: Sequence[PDFSource],
    intent: str,
    client: CompletionClient,
    *,
    on_progress: ProgressCallback | None = None,
    config: KnowledgeConfig | None = None,
) -> str:
    """Extract, chunk, analyze, consolidate, and report on one or more PDFs."""
    if not sources:
        raise DocumentProcessingError(
            "extraction",
            "Upload at least one PDF to analyze a source document.",
        )
    if not intent.strip():
        raise DocumentProcessingError(
            "intent",
            "Add a clear task request before analyzing the uploaded PDFs.",
        )
    try:
        active_config = config or KnowledgeConfig.from_env()
        active_config.validate()
    except ValueError as exc:
        raise DocumentProcessingError("configuration", str(exc)) from exc

    pages, total_pages = _extract_pages(sources, on_progress)
    source_pages: dict[tuple[str, int], list[str]] = {}
    for _, filename, page_number, text in pages:
        source_pages.setdefault((filename, page_number), []).append(text)
    chunks = _create_chunks(pages, active_config, on_progress)
    findings: list[dict[str, Any]] = []
    total_chunks = len(chunks)
    for chunk_index, chunk in enumerate(chunks, start=1):
        _report_progress(
            on_progress,
            "analyzing_chunks",
            chunk_index,
            total_chunks,
            f"Analyzing chunks {chunk_index}/{total_chunks} · "
            f"{chunk.source_filename}, page {chunk.page_number}",
        )
        findings.extend(
            _analyze_chunk(client, chunk, intent, active_config, on_progress)
        )
    _report_progress(
        on_progress,
        "consolidating_findings",
        0,
        0,
        f"Consolidating findings from {total_chunks} chunks",
    )
    consolidated = _consolidate_all(
        client,
        findings,
        intent,
        active_config,
        on_progress,
        source_pages,
    )

    _report_progress(
        on_progress,
        "generating_report",
        0,
        0,
        f"Generating final report from {len(consolidated)} compact finding groups",
    )
    final_messages = _final_messages(intent, consolidated)
    try:
        response = _complete(
            client,
            final_messages,
            stage="final_report",
            config=active_config,
        )
    except _ModelContextExceeded as exc:
        raise ContextLengthError("final_report", str(exc)) from exc
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise KnowledgeAnalysisError(
            "final_report",
            f"Could not generate the final report: {exc}",
        ) from exc
    parsed_report = _parse_object(response, "final_report")
    report, omitted_count = _render_final_report(
        parsed_report,
        _known_source_refs(consolidated),
        source_pages,
        consolidated,
    )
    uncited_count = _known_uncited_count(consolidated) + omitted_count
    if uncited_count:
        note = (
            f"Evidence note: {uncited_count} candidate finding(s) were excluded "
            "because no verifiable source quotation was available."
        )
        if re.search(r"(?im)^#{1,6}\s*Remaining Uncertainties\s*:?\s*$", report):
            report = report.rstrip() + "\n\n" + note
        else:
            report = report.rstrip() + "\n\n## Remaining Uncertainties\n\n" + note

    _report_progress(
        on_progress,
        "generating_report",
        1,
        1,
        f"Report complete · {total_pages} pages, {len(findings)} chunks analyzed",
    )
    return report
