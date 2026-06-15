import asyncio
import base64
import logging
from typing import List, Tuple
from urllib.parse import urlparse

import fitz  # pymupdf
import httpx

from app.config import settings

logger = logging.getLogger(__name__)


async def _download_s3(bucket: str, key: str) -> bytes:
    import boto3

    def _sync() -> bytes:
        kwargs = {}
        if settings.aws_access_key_id:
            kwargs["aws_access_key_id"] = settings.aws_access_key_id
        if settings.aws_secret_access_key:
            kwargs["aws_secret_access_key"] = settings.aws_secret_access_key
        if settings.aws_region:
            kwargs["region_name"] = settings.aws_region
        if settings.aws_s3_endpoint_url:
            kwargs["endpoint_url"] = settings.aws_s3_endpoint_url

        s3 = boto3.client("s3", **kwargs)
        obj = s3.get_object(Bucket=bucket, Key=key)
        return obj["Body"].read()

    return await asyncio.to_thread(_sync)


async def download_document(url: str) -> bytes:
    parsed = urlparse(url)

    if parsed.scheme == "s3":
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        return await _download_s3(bucket, key)

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(120.0),
        headers={"User-Agent": "BOE-AI-Server/1.0"},
    ) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.content


async def _ocr_page_with_claude(img_bytes: bytes, page_num: int) -> str:
    """Usa Claude Vision para transcribir una página rasterizada."""
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    img_b64 = base64.standard_b64encode(img_bytes).decode()

    response = await client.messages.create(
        model=settings.model_name,
        max_tokens=4096,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": img_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": (
                            "Transcribe exactamente todo el texto visible en esta página. "
                            "Mantén la estructura y el formato original (saltos de línea, "
                            "columnas, tablas). Solo el texto, sin comentarios."
                        ),
                    },
                ],
            }
        ],
    )
    return response.content[0].text


async def extract_pages_from_pdf(
    pdf_bytes: bytes, ocr: bool = True
) -> Tuple[List[str], int, str]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)

    raw_texts: List[str] = []
    rasterized: dict = {}  # page_index -> png bytes

    for i, page in enumerate(doc):
        text = page.get_text().strip()
        raw_texts.append(text)
        if ocr and len(text) < settings.ocr_min_chars:
            mat = fitz.Matrix(2, 2)  # zoom 2x para mejor calidad OCR
            pix = page.get_pixmap(matrix=mat)
            rasterized[i] = pix.tobytes("png")

    if rasterized:
        logger.info(f"OCR necesario para {len(rasterized)}/{total_pages} páginas rasterizadas")
        indices = list(rasterized.keys())
        ocr_results = await asyncio.gather(
            *[_ocr_page_with_claude(rasterized[i], i) for i in indices],
            return_exceptions=True,
        )
        for idx, result in zip(indices, ocr_results):
            if isinstance(result, Exception):
                logger.warning(f"OCR falló en página {idx + 1}: {result}")
            else:
                raw_texts[idx] = result

    title = "Documento"
    meta = doc.metadata
    if meta.get("title"):
        title = meta["title"][:200]
    elif raw_texts and raw_texts[0]:
        for line in raw_texts[0].strip().split("\n")[:5]:
            if len(line.strip()) > 10:
                title = line.strip()[:200]
                break

    doc.close()
    return raw_texts, total_pages, title


def create_chunks(
    pages: List[str], chunk_size: int = 6000, overlap_pages: int = 1
) -> List[dict]:
    chunks = []
    current_texts: List[str] = []
    current_text = ""
    chunk_start_page = 0

    for page_num, page_text in enumerate(pages):
        page_clean = page_text.strip()
        if not page_clean:
            continue

        if len(current_text) + len(page_clean) > chunk_size and current_text:
            chunks.append(
                {
                    "index": len(chunks),
                    "text": current_text.strip(),
                    "page_start": chunk_start_page + 1,
                    "page_end": page_num,
                    "page_count": len(current_texts),
                }
            )
            if overlap_pages > 0 and current_texts:
                overlap = current_texts[-overlap_pages:]
                current_texts = overlap + [page_clean]
                current_text = "\n\n".join(current_texts)
                chunk_start_page = page_num - overlap_pages
            else:
                current_texts = [page_clean]
                current_text = page_clean
                chunk_start_page = page_num
        else:
            if not current_text:
                chunk_start_page = page_num
            current_texts.append(page_clean)
            current_text = "\n\n".join(current_texts)

    if current_text.strip():
        chunks.append(
            {
                "index": len(chunks),
                "text": current_text.strip(),
                "page_start": chunk_start_page + 1,
                "page_end": len(pages),
                "page_count": len(current_texts),
            }
        )

    return chunks
