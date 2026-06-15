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


class AlarmCheckState(TypedDict):
    chunks: List[dict]
    alarms: List[dict]
    alarm_matches: Annotated[List[dict], operator.add]
    document_title: str
    total_pages: int
    final_result: Optional[dict]
    context_length: int


class ChunkAlarmState(TypedDict):
    chunk: dict
    alarms: List[dict]
    context_length: int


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


def build_alarm_descriptions(alarms: List[dict]) -> str:
    lines = []
    for alarm in alarms:
        alarm_type = alarm.get("type", "keyword")
        description = alarm.get("description", "")
        desc_part = f" ({description})" if description else ""
        lines.append(
            f"- ID: {alarm['id']} | Nombre: {alarm['name']} | Tipo: {alarm_type} | Valor: {alarm['value']}{desc_part}"
        )
    return "\n".join(lines)


async def check_alarms_in_chunk(state: ChunkAlarmState) -> dict:
    chunk = state["chunk"]
    alarms = state["alarms"]
    context_length = state.get("context_length", 500)

    llm = get_llm(max_tokens=3000)

    alarm_descriptions = build_alarm_descriptions(alarms)

    system = SystemMessage(
        content="Eres un experto analista del BOE especializado en detección de alertas. Responde siempre con JSON válido únicamente."
    )
    user = HumanMessage(
        content=f"""Analiza el siguiente fragmento del BOE (páginas {chunk['page_start']}-{chunk['page_end']}) y detecta si aparece alguna de las alarmas definidas.

ALARMAS A DETECTAR:
{alarm_descriptions}

TIPOS DE ALARMA:
- keyword: busca la palabra o frase exacta (o variantes muy cercanas)
- entity: busca menciones de una empresa, persona u organización específica
- topic: busca contenido relacionado con el tema indicado (búsqueda semántica)
- pattern: busca el patrón descrito (número de registro, formato específico, etc.)

TEXTO DEL DOCUMENTO (páginas {chunk['page_start']}-{chunk['page_end']}):
{chunk['text'][:5500]}

Para cada alarma encontrada, proporciona el contexto exacto ({context_length} caracteres aprox.) donde aparece.
Si una alarma no se encuentra, NO la incluyas en el resultado.

Responde SOLO con este JSON:
{{
  "matches": [
    {{
      "alarm_id": "id de la alarma",
      "alarm_name": "nombre de la alarma",
      "alarm_type": "tipo",
      "matched_text": "texto exacto que coincide con la alarma",
      "context": "contexto amplio donde aparece la coincidencia ({context_length} caracteres)",
      "page_numbers": [número de páginas donde aparece],
      "relevance_score": 0.0 a 1.0,
      "explanation": "explicación de por qué coincide con la alarma"
    }}
  ]
}}"""
    )

    try:
        response = await llm.ainvoke([system, user])
        result = parse_json(extract_text(response))
        matches = result.get("matches", [])
        for match in matches:
            if not match.get("page_numbers"):
                match["page_numbers"] = list(
                    range(chunk["page_start"], chunk["page_end"] + 1)
                )
        return {"alarm_matches": matches}
    except Exception as e:
        logger.error(f"Error checking alarms in chunk {chunk['index']}: {e}")
        return {"alarm_matches": []}


async def create_alarm_report(state: AlarmCheckState) -> dict:
    llm = get_llm(max_tokens=2048)

    matches = state["alarm_matches"]
    alarms = state["alarms"]

    deduplicated: dict = {}
    for match in matches:
        alarm_id = match.get("alarm_id", "")
        matched_text = match.get("matched_text", "")
        key = f"{alarm_id}::{matched_text[:50]}"
        if key not in deduplicated:
            deduplicated[key] = match
        else:
            existing = deduplicated[key]
            existing_pages = set(existing.get("page_numbers", []))
            new_pages = set(match.get("page_numbers", []))
            existing["page_numbers"] = sorted(existing_pages | new_pages)
            if match.get("relevance_score", 0) > existing.get("relevance_score", 0):
                existing["relevance_score"] = match["relevance_score"]

    final_matches = list(deduplicated.values())
    final_matches.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)

    alarm_summary_parts = []
    for alarm in alarms:
        alarm_matches_for_id = [
            m for m in final_matches if m.get("alarm_id") == alarm["id"]
        ]
        count = len(alarm_matches_for_id)
        if count > 0:
            alarm_summary_parts.append(
                f"- {alarm['name']}: {count} coincidencia(s) encontrada(s)"
            )
        else:
            alarm_summary_parts.append(f"- {alarm['name']}: sin coincidencias")

    if final_matches:
        matches_text = "\n".join(
            [
                f"Alarma '{m.get('alarm_name')}': {m.get('matched_text', '')[:100]} (páginas {m.get('page_numbers', [])})"
                for m in final_matches[:10]
            ]
        )
        system = SystemMessage(
            content="Eres un experto analista del BOE. Responde en español con JSON válido."
        )
        user = HumanMessage(
            content=f"""Documento: "{state['document_title']}" ({state['total_pages']} páginas)
Alarmas verificadas: {len(alarms)}
Total coincidencias encontradas: {len(final_matches)}

COINCIDENCIAS PRINCIPALES:
{matches_text}

RESUMEN POR ALARMA:
{chr(10).join(alarm_summary_parts)}

Escribe un resumen ejecutivo conciso de los hallazgos. Responde SOLO con:
{{"summary": "resumen ejecutivo de los hallazgos de alarmas"}}"""
        )
        try:
            response = await llm.ainvoke([system, user])
            result = parse_json(extract_text(response))
            summary = result.get("summary", "")
        except Exception:
            summary = f"Se encontraron {len(final_matches)} coincidencias en {len(alarms)} alarmas verificadas."
    else:
        summary = f"No se encontraron coincidencias para ninguna de las {len(alarms)} alarmas verificadas en el documento."

    return {
        "final_result": {
            "document_title": state["document_title"],
            "total_pages": state["total_pages"],
            "alarms_checked": len(alarms),
            "total_matches": len(final_matches),
            "matches": final_matches,
            "summary": summary,
        }
    }


def fan_out_alarm_chunks(state: AlarmCheckState):
    return [
        Send(
            "check_alarms_in_chunk",
            {
                "chunk": chunk,
                "alarms": state["alarms"],
                "context_length": state["context_length"],
            },
        )
        for chunk in state["chunks"]
    ]


def build_alarm_graph():
    builder = StateGraph(AlarmCheckState)
    builder.add_node("check_alarms_in_chunk", check_alarms_in_chunk)
    builder.add_node("create_alarm_report", create_alarm_report)
    builder.add_conditional_edges(
        START, fan_out_alarm_chunks, ["check_alarms_in_chunk"]
    )
    builder.add_edge("check_alarms_in_chunk", "create_alarm_report")
    builder.add_edge("create_alarm_report", END)
    return builder.compile()


alarm_graph = build_alarm_graph()
