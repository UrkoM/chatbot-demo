import json
import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.graphs.alarms import alarm_graph
from app.schemas import AlarmCheckRequest, AlarmCheckResult, AlarmMatch
from app.utils import create_chunks, download_document, extract_pages_from_pdf

logger = logging.getLogger(__name__)

router = APIRouter()


async def run_alarms_pipeline(
    pdf_bytes: bytes,
    alarms: list,
    context_length: int = 500,
) -> AlarmCheckResult:
    pages, total_pages, title = await extract_pages_from_pdf(pdf_bytes)
    chunks = create_chunks(pages)

    if not chunks:
        raise HTTPException(status_code=422, detail="No se pudo extraer texto del documento PDF.")

    alarms_dicts = [
        a.model_dump() if hasattr(a, "model_dump") else dict(a) for a in alarms
    ]

    initial_state = {
        "chunks": chunks,
        "alarms": alarms_dicts,
        "alarm_matches": [],
        "document_title": title,
        "total_pages": total_pages,
        "final_result": None,
        "context_length": context_length,
    }

    result = await alarm_graph.ainvoke(initial_state)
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
        processing_info={
            "chunks_processed": len(chunks),
            "context_length": context_length,
        },
    )


@router.post("/alarms/check", response_model=AlarmCheckResult)
async def check_alarms_from_url(request: AlarmCheckRequest):
    if not request.document_url:
        raise HTTPException(
            status_code=422, detail="Se requiere document_url para este endpoint."
        )
    if not request.alarms:
        raise HTTPException(status_code=422, detail="Se requiere al menos una alarma.")

    try:
        pdf_bytes = await download_document(request.document_url)
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"No se pudo descargar el documento: {e}"
        )

    return await run_alarms_pipeline(
        pdf_bytes=pdf_bytes,
        alarms=request.alarms,
        context_length=request.context_length,
    )


@router.post("/alarms/check/upload", response_model=AlarmCheckResult)
async def check_alarms_from_upload(
    file: UploadFile = File(..., description="Archivo PDF del BOE"),
    alarms: str = Form(..., description="JSON array de alarmas"),
    context_length: int = Form(500),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Solo se aceptan archivos PDF.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=422, detail="El archivo está vacío.")

    try:
        alarms_data = json.loads(alarms)
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=422, detail=f"El JSON de alarmas no es válido: {e}"
        )

    if not alarms_data:
        raise HTTPException(status_code=422, detail="Se requiere al menos una alarma.")

    return await run_alarms_pipeline(
        pdf_bytes=pdf_bytes,
        alarms=alarms_data,
        context_length=context_length,
    )
