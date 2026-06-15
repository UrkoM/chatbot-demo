import logging
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.graphs.summarize import summarize_graph
from app.schemas import DocumentSummary, EntityList, SectionSummary, SummarizeRequest
from app.utils import create_chunks, download_document, extract_pages_from_pdf

logger = logging.getLogger(__name__)

router = APIRouter()


async def run_summarize_pipeline(
    pdf_bytes: bytes,
    max_summary_length: int = 2000,
    language: str = "es",
    include_entities: bool = True,
) -> DocumentSummary:
    pages, total_pages, title = await extract_pages_from_pdf(pdf_bytes)
    chunks = create_chunks(pages)

    if not chunks:
        raise HTTPException(status_code=422, detail="No se pudo extraer texto del documento PDF.")

    initial_state = {
        "chunks": chunks,
        "chunk_summaries": [],
        "document_title": title,
        "total_pages": total_pages,
        "final_summary": None,
        "max_summary_length": max_summary_length,
        "language": language,
        "include_entities": include_entities,
    }

    result = await summarize_graph.ainvoke(initial_state)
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
    entities = EntityList(
        companies=raw_entities.get("companies", []),
        people=raw_entities.get("people", []),
        places=raw_entities.get("places", []),
        legal_references=raw_entities.get("legal_references", []),
    )

    return DocumentSummary(
        document_title=final.get("document_title", title),
        publication_date=final.get("publication_date"),
        total_pages=total_pages,
        executive_summary=final.get("executive_summary", ""),
        key_points=final.get("key_points", []),
        sections=sections,
        entities=entities,
        processing_info={
            "chunks_processed": len(chunks),
            "language": language,
        },
    )


@router.post("/summarize", response_model=DocumentSummary)
async def summarize_from_url(request: SummarizeRequest):
    if not request.document_url:
        raise HTTPException(
            status_code=422, detail="Se requiere document_url para este endpoint."
        )
    try:
        pdf_bytes = await download_document(request.document_url)
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"No se pudo descargar el documento: {e}"
        )

    return await run_summarize_pipeline(
        pdf_bytes=pdf_bytes,
        max_summary_length=request.max_summary_length,
        language=request.language,
        include_entities=request.include_entities,
    )


@router.post("/summarize/upload", response_model=DocumentSummary)
async def summarize_from_upload(
    file: UploadFile = File(..., description="Archivo PDF del BOE"),
    max_summary_length: int = Form(2000),
    language: str = Form("es"),
    include_entities: bool = Form(True),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Solo se aceptan archivos PDF.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=422, detail="El archivo está vacío.")

    return await run_summarize_pipeline(
        pdf_bytes=pdf_bytes,
        max_summary_length=max_summary_length,
        language=language,
        include_entities=include_entities,
    )
