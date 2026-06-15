import json
import logging
import operator
from typing import Annotated, Any, List, Optional, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.config import settings

logger = logging.getLogger(__name__)


class SummarizeState(TypedDict):
    chunks: List[dict]
    chunk_summaries: Annotated[List[dict], operator.add]
    document_title: str
    total_pages: int
    final_summary: Optional[dict]
    max_summary_length: int
    language: str
    include_entities: bool


class ChunkSummarizeState(TypedDict):
    chunk: dict


def get_llm(max_tokens: int = 4096) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.model_name,
        anthropic_api_key=settings.anthropic_api_key,
        max_tokens=max_tokens,
    )


def extract_text(response: Any) -> str:
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        for block in content:
            if hasattr(block, "type") and block.type == "text":
                return block.text
            if isinstance(block, dict) and block.get("type") == "text":
                return block.get("text", "")
    return str(content)


def parse_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if lines[-1] == "```" else "\n".join(lines[1:])
        text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


async def summarize_chunk(state: ChunkSummarizeState) -> dict:
    chunk = state["chunk"]
    llm = get_llm(max_tokens=2048)

    system = SystemMessage(
        content="Eres un experto analista del BOE (Boletín Oficial del Estado). Responde siempre con JSON válido únicamente."
    )
    user = HumanMessage(
        content=f"""Analiza este fragmento del BOE (páginas {chunk['page_start']}-{chunk['page_end']}).

TEXTO:
{chunk['text'][:5500]}

Responde SOLO con este JSON (sin explicaciones adicionales):
{{
  "section_title": "título descriptivo de esta sección",
  "summary": "resumen detallado del contenido",
  "key_points": ["punto clave 1", "punto clave 2"],
  "entities": {{
    "companies": ["empresa1", "empresa2"],
    "people": ["persona1", "persona2"],
    "places": ["lugar1", "lugar2"],
    "legal_references": ["Ley X/XXXX", "Real Decreto X/XXXX"]
  }}
}}"""
    )

    try:
        response = await llm.ainvoke([system, user])
        result = parse_json(extract_text(response))
        result.update(
            {
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "chunk_index": chunk["index"],
            }
        )
        return {"chunk_summaries": [result]}
    except Exception as e:
        logger.error(f"Error summarizing chunk {chunk['index']}: {e}")
        return {
            "chunk_summaries": [
                {
                    "chunk_index": chunk["index"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "section_title": f"Sección pp. {chunk['page_start']}-{chunk['page_end']}",
                    "summary": "No se pudo procesar esta sección.",
                    "key_points": [],
                    "entities": {
                        "companies": [],
                        "people": [],
                        "places": [],
                        "legal_references": [],
                    },
                }
            ]
        }


async def create_final_summary(state: SummarizeState) -> dict:
    llm = get_llm(max_tokens=4096)
    sorted_summaries = sorted(
        state["chunk_summaries"], key=lambda x: x.get("chunk_index", 0)
    )

    entities: dict = {
        "companies": set(),
        "people": set(),
        "places": set(),
        "legal_references": set(),
    }
    sections_text = []

    for s in sorted_summaries:
        sections_text.append(
            f"### {s.get('section_title')} (pp. {s.get('page_start')}-{s.get('page_end')})\n{s.get('summary', '')}"
        )
        for key in entities:
            entities[key].update(s.get("entities", {}).get(key, []))

    final_entities = {k: sorted(list(v))[:20] for k, v in entities.items()}

    lang_instruction = (
        "Responde en español."
        if state.get("language", "es") == "es"
        else "Respond in English."
    )

    system = SystemMessage(
        content=f"Eres un experto analista del BOE. {lang_instruction} Responde únicamente con JSON válido."
    )
    user = HumanMessage(
        content=f"""Documento: "{state['document_title']}" ({state['total_pages']} páginas en total)

RESÚMENES DE SECCIONES:
{chr(10).join(sections_text)[:7000]}

Crea un resumen ejecutivo completo. Responde SOLO con este JSON:
{{
  "document_title": "título oficial del documento",
  "executive_summary": "resumen ejecutivo detallado (mínimo 300 palabras)",
  "key_points": ["punto 1", "punto 2", "punto 3"],
  "sections": [
    {{
      "title": "nombre de la sección",
      "pages": "X-Y",
      "summary": "resumen de la sección",
      "key_points": ["punto 1"]
    }}
  ]
}}"""
    )

    try:
        response = await llm.ainvoke([system, user])
        result = parse_json(extract_text(response))
        result["entities"] = final_entities
        result["total_pages"] = state["total_pages"]
        return {"final_summary": result}
    except Exception as e:
        logger.error(f"Error creating final summary: {e}")
        return {
            "final_summary": {
                "document_title": state["document_title"],
                "executive_summary": "Error al generar el resumen ejecutivo.",
                "key_points": [],
                "sections": [],
                "entities": final_entities,
                "total_pages": state["total_pages"],
            }
        }


def fan_out_chunks(state: SummarizeState):
    return [Send("summarize_chunk", {"chunk": chunk}) for chunk in state["chunks"]]


def build_summarize_graph():
    builder = StateGraph(SummarizeState)
    builder.add_node("summarize_chunk", summarize_chunk)
    builder.add_node("create_final_summary", create_final_summary)
    builder.add_conditional_edges(START, fan_out_chunks, ["summarize_chunk"])
    builder.add_edge("summarize_chunk", "create_final_summary")
    builder.add_edge("create_final_summary", END)
    return builder.compile()


summarize_graph = build_summarize_graph()
