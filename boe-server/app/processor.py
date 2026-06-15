"""
Lógica de procesamiento compartida entre los routers HTTP y el worker SQS.
"""
import logging
from typing import List

from app.graphs.alarms import alarm_graph
from app.graphs.summarize import summarize_graph
from app.schemas import (
    AlarmCheckResult,
    AlarmMatch,
    DocumentSummary,
    EntityList,
    ExtractResult,
    PageText,
    SectionSummary,
)
from app.utils import create_chunks, extract_pages_from_pdf

logger = logging.getLogger(__name__)


async def process_summarize(
    pdf_bytes: bytes,
    max_summary_length: int = 2000,
    language: str = "es",
    include_entities: bool = True,
) -> DocumentSummary:
    pages, total_pages, title = await extract_pages_from_pdf(pdf_bytes)
    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No se pudo extraer texto del documento PDF.")

    result = await summarize_graph.ainvoke(
        {
            "chunks": chunks,
            "chunk_summaries": [],
            "document_title": title,
            "total_pages": total_pages,
            "final_summary": None,
            "max_summary_length": max_summary_length,
            "language": language,
            "include_entities": include_entities,
        }
    )
    final = result.get("final_summary", {})

    sections = [
        SectionSummary(
            title=s.get("title", s.get("section_title", "Sin título")),
            pages=s.get("pages", f"{s.get('page_start', '?')}-{s.get('page_end', '?')}"),
            summary=s.get("summary", ""),
            key_points=s.get("key_points", []),
        )
        for s in final.get("sections", [])
    ]

    raw_entities = final.get("entities", {})
    return DocumentSummary(
        document_title=final.get("document_title", title),
        publication_date=final.get("publication_date"),
        total_pages=total_pages,
        executive_summary=final.get("executive_summary", ""),
        key_points=final.get("key_points", []),
        sections=sections,
        entities=EntityList(
            companies=raw_entities.get("companies", []),
            people=raw_entities.get("people", []),
            places=raw_entities.get("places", []),
            legal_references=raw_entities.get("legal_references", []),
        ),
        processing_info={"chunks_processed": len(chunks), "language": language},
    )


async def process_alarms(
    pdf_bytes: bytes,
    alarms: List[dict],
    context_length: int = 500,
) -> AlarmCheckResult:
    pages, total_pages, title = await extract_pages_from_pdf(pdf_bytes)
    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No se pudo extraer texto del documento PDF.")

    result = await alarm_graph.ainvoke(
        {
            "chunks": chunks,
            "alarms": alarms,
            "alarm_matches": [],
            "document_title": title,
            "total_pages": total_pages,
            "final_result": None,
            "context_length": context_length,
        }
    )
    final = result.get("final_result", {})

    matches = [
        AlarmMatch(
            alarm_id=m.get("alarm_id", ""),
            alarm_name=m.get("alarm_name", ""),
            alarm_type=m.get("alarm_type", "keyword"),
            matched_text=m.get("matched_text", ""),
            context=m.get("context", ""),
            page_numbers=m.get("page_numbers", []),
            relevance_score=float(m.get("relevance_score", 0.0)),
            explanation=m.get("explanation", ""),
        )
        for m in final.get("matches", [])
    ]

    return AlarmCheckResult(
        document_title=final.get("document_title", title),
        total_pages=total_pages,
        alarms_checked=final.get("alarms_checked", len(alarms)),
        total_matches=final.get("total_matches", len(matches)),
        matches=matches,
        summary=final.get("summary", ""),
        processing_info={"chunks_processed": len(chunks), "context_length": context_length},
    )


async def process_extract(pdf_bytes: bytes, ocr: bool = True) -> ExtractResult:
    pages, total_pages, title = await extract_pages_from_pdf(pdf_bytes, ocr=ocr)

    page_objects = [
        PageText(page_number=i + 1, text=text, char_count=len(text))
        for i, text in enumerate(pages)
    ]
    pages_with_text = sum(1 for p in page_objects if p.char_count > 0)
    full_text = "\n\n---\n\n".join(
        f"[Página {p.page_number}]\n{p.text}" for p in page_objects if p.text
    )

    return ExtractResult(
        document_title=title,
        total_pages=total_pages,
        pages_with_text=pages_with_text,
        pages=page_objects,
        full_text=full_text,
        processing_info={"ocr_enabled": ocr},
    )
