import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.processor import process_extract
from app.schemas import ExtractRequest, ExtractResult
from app.utils import download_document

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/extract", response_model=ExtractResult)
async def extract_from_url(request: ExtractRequest):
    if not request.document_url:
        raise HTTPException(status_code=422, detail="Se requiere document_url.")
    try:
        pdf_bytes = await download_document(request.document_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"No se pudo descargar el documento: {e}")

    return await process_extract(pdf_bytes, ocr=request.ocr)


@router.post("/extract/upload", response_model=ExtractResult)
async def extract_from_upload(
    file: UploadFile = File(...),
    ocr: bool = Form(True),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Solo se aceptan archivos PDF.")
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=422, detail="El archivo está vacío.")

    return await process_extract(pdf_bytes, ocr=ocr)
