import io
import logging
from typing import List, Tuple

import httpx
from pypdf import PdfReader

logger = logging.getLogger(__name__)


async def download_document(url: str) -> bytes:
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(120.0),
        headers={"User-Agent": "BOE-AI-Server/1.0"},
    ) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.content


def extract_pages_from_pdf(pdf_bytes: bytes) -> Tuple[List[str], int, str]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)
    pages = [page.extract_text() or "" for page in reader.pages]

    title = "Boletín Oficial del Estado"
    if reader.metadata and reader.metadata.title:
        title = reader.metadata.title[:200]
    elif pages and pages[0]:
        for line in pages[0].strip().split("\n")[:5]:
            if len(line.strip()) > 10:
                title = line.strip()[:200]
                break

    return pages, total_pages, title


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
