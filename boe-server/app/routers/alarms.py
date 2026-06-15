import json
import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.processor import process_alarms
from app.schemas import AlarmCheckRequest, AlarmCheckResult
from app.utils import download_document

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/alarms/check", response_model=AlarmCheckResult)
async def check_alarms_from_url(request: AlarmCheckRequest):
    if not request.document_url:
        raise HTTPException(status_code=422, detail="Se requiere document_url.")
    if not request.alarms:
        raise HTTPException(status_code=422, detail="Se requiere al menos una alarma.")

    try:
        pdf_bytes = await download_document(request.document_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"No se pudo descargar el documento: {e}")

    alarms_dicts = [a.model_dump() for a in request.alarms]
    try:
        return await process_alarms(pdf_bytes, alarms_dicts, request.context_length)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/alarms/check/upload", response_model=AlarmCheckResult)
async def check_alarms_from_upload(
    file: UploadFile = File(...),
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
        raise HTTPException(status_code=422, detail=f"JSON de alarmas inválido: {e}")

    if not alarms_data:
        raise HTTPException(status_code=422, detail="Se requiere al menos una alarma.")

    try:
        return await process_alarms(pdf_bytes, alarms_data, context_length)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
