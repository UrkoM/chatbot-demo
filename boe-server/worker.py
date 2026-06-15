"""
Worker SQS: lee mensajes de la cola de entrada, procesa documentos BOE
y envía los resultados a la cola de salida.

Arrancar:
    python worker.py

Formato del mensaje de entrada (JSON):
{
  "job_id": "uuid-opcional",
  "operation": "summarize" | "alarms" | "extract",
  "document_url": "s3://bucket/key.pdf"  (o https://...),
  "params": {
    // summarize:
    "language": "es",
    "max_summary_length": 2000,
    "include_entities": true,
    // alarms:
    "context_length": 500,
    // extract:
    "ocr": true
  },
  "alarms": [  // solo si operation = "alarms"
    {"id": "1", "name": "Banco X", "type": "entity", "value": "Banco X"}
  ]
}

Formato del mensaje de salida (JSON):
{
  "job_id": "...",
  "operation": "...",
  "document_url": "...",
  "status": "success" | "error",
  "result": { ... },   // el resultado completo
  "error": null | "mensaje de error"
}
"""

import asyncio
import json
import logging
import signal
import sys
from typing import Optional

import boto3
from botocore.exceptions import ClientError

from app.config import settings
from app.processor import process_alarms, process_extract, process_summarize
from app.utils import download_document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("boe-worker")

_running = True


def _stop(sig, frame):
    global _running
    logger.info("Señal recibida, parando worker...")
    _running = False


signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)


def _sqs_client():
    kwargs = {}
    if settings.aws_access_key_id:
        kwargs["aws_access_key_id"] = settings.aws_access_key_id
    if settings.aws_secret_access_key:
        kwargs["aws_secret_access_key"] = settings.aws_secret_access_key
    if settings.aws_region:
        kwargs["region_name"] = settings.aws_region
    if settings.aws_s3_endpoint_url:
        kwargs["endpoint_url"] = settings.aws_s3_endpoint_url
    return boto3.client("sqs", **kwargs)


async def _process_body(body: dict) -> dict:
    job_id = body.get("job_id", "")
    operation = body.get("operation", "summarize")
    document_url: Optional[str] = body.get("document_url")
    params: dict = body.get("params", {})
    alarms: list = body.get("alarms", [])

    if not document_url:
        raise ValueError("El mensaje no contiene 'document_url'.")

    logger.info(f"[{job_id}] Descargando {document_url}")
    pdf_bytes = await download_document(document_url)

    logger.info(f"[{job_id}] Procesando operación '{operation}'")

    if operation == "summarize":
        result = await process_summarize(
            pdf_bytes,
            max_summary_length=params.get("max_summary_length", 2000),
            language=params.get("language", "es"),
            include_entities=params.get("include_entities", True),
        )
        return result.model_dump()

    elif operation == "alarms":
        if not alarms:
            raise ValueError("La operación 'alarms' requiere el campo 'alarms'.")
        result = await process_alarms(
            pdf_bytes,
            alarms=alarms,
            context_length=params.get("context_length", 500),
        )
        return result.model_dump()

    elif operation == "extract":
        result = await process_extract(
            pdf_bytes,
            ocr=params.get("ocr", True),
        )
        return result.model_dump()

    else:
        raise ValueError(f"Operación desconocida: '{operation}'. Usa summarize, alarms o extract.")


async def handle_message(sqs, message: dict) -> None:
    receipt_handle = message["ReceiptHandle"]
    raw_body = message.get("Body", "{}")

    try:
        body = json.loads(raw_body)
    except json.JSONDecodeError as e:
        logger.error(f"Mensaje con JSON inválido, descartando: {e}")
        await asyncio.to_thread(
            sqs.delete_message,
            QueueUrl=settings.sqs_input_queue_url,
            ReceiptHandle=receipt_handle,
        )
        return

    job_id = body.get("job_id", "?")
    document_url = body.get("document_url", "")
    operation = body.get("operation", "summarize")

    try:
        result_data = await _process_body(body)

        output = {
            "job_id": job_id,
            "operation": operation,
            "document_url": document_url,
            "status": "success",
            "result": result_data,
            "error": None,
        }
        logger.info(f"[{job_id}] OK — enviando resultado a la cola de salida")

    except Exception as e:
        logger.error(f"[{job_id}] Error procesando mensaje: {e}", exc_info=True)
        output = {
            "job_id": job_id,
            "operation": operation,
            "document_url": document_url,
            "status": "error",
            "result": None,
            "error": str(e),
        }

    # Enviar resultado a la cola de salida
    await asyncio.to_thread(
        sqs.send_message,
        QueueUrl=settings.sqs_output_queue_url,
        MessageBody=json.dumps(output, ensure_ascii=False, default=str),
    )

    # Eliminar mensaje de la cola de entrada (procesado o error registrado)
    await asyncio.to_thread(
        sqs.delete_message,
        QueueUrl=settings.sqs_input_queue_url,
        ReceiptHandle=receipt_handle,
    )


async def worker_loop():
    if not settings.sqs_input_queue_url or not settings.sqs_output_queue_url:
        logger.error(
            "SQS_INPUT_QUEUE_URL y SQS_OUTPUT_QUEUE_URL deben estar configuradas en .env"
        )
        sys.exit(1)

    sqs = _sqs_client()
    logger.info(f"Worker arrancado. Escuchando: {settings.sqs_input_queue_url}")

    while _running:
        try:
            response = await asyncio.to_thread(
                sqs.receive_message,
                QueueUrl=settings.sqs_input_queue_url,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=20,          # long polling
                VisibilityTimeout=600,       # 10 min para docs grandes con OCR
            )
            messages = response.get("Messages", [])

            for msg in messages:
                await handle_message(sqs, msg)

        except ClientError as e:
            logger.error(f"Error SQS: {e}")
            await asyncio.sleep(5)
        except Exception as e:
            logger.error(f"Error inesperado: {e}", exc_info=True)
            await asyncio.sleep(5)

    logger.info("Worker parado.")


if __name__ == "__main__":
    asyncio.run(worker_loop())
