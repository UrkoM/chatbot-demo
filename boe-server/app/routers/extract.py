import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas import ExtractRequest, ExtractResult, PageText
from app.utils import download_document, extract_pages_from_pdf

logger = logging.getLogger(__name__)

router = APIRouter()


async def run_extract_pipeline(pdf_bytes: bytes, ocr: bool = True) -> ExtractResult:
    pages, total_pages, title = await extract_pages_from_pdf(pdf_bytes, ocr=ocr)

    page_objects = [
        PageText(
            page_number=i + 1,
            text=text,
            char_count=len(text),
        )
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


@router.post("/extract", response_model=ExtractResult)
async def extract_from_url(request: ExtractRequest):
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

    return await run_extract_pipeline(pdf_bytes, ocr=request.ocr)


@router.post("/extract/upload", response_model=ExtractResult)
async def extract_from_upload(
    file: UploadFile = File(..., description="Archivo PDF"),
    ocr: bool = Form(True, description="Aplicar OCR en páginas rasterizadas"),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Solo se aceptan archivos PDF.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=422, detail="El archivo está vacío.")

    return await run_extract_pipeline(pdf_bytes, ocr=ocr)
