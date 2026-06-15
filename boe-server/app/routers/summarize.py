import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.processor import process_summarize
from app.schemas import DocumentSummary, SummarizeRequest
from app.utils import download_document

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/summarize", response_model=DocumentSummary)
async def summarize_from_url(request: SummarizeRequest):
    if not request.document_url:
        raise HTTPException(status_code=422, detail="Se requiere document_url.")
    try:
        pdf_bytes = await download_document(request.document_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"No se pudo descargar el documento: {e}")

    try:
        return await process_summarize(
            pdf_bytes,
            max_summary_length=request.max_summary_length,
            language=request.language,
            include_entities=request.include_entities,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/summarize/upload", response_model=DocumentSummary)
async def summarize_from_upload(
    file: UploadFile = File(...),
    max_summary_length: int = Form(2000),
    language: str = Form("es"),
    include_entities: bool = Form(True),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Solo se aceptan archivos PDF.")
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=422, detail="El archivo está vacío.")

    try:
        return await process_summarize(pdf_bytes, max_summary_length, language, include_entities)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
