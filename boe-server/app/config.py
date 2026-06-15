from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str
    model_name: str = "claude-opus-4-8"
    chunk_size_chars: int = 6000
    chunk_overlap_pages: int = 1
    max_concurrent_llm_calls: int = 10

    # OCR: páginas con menos de este número de chars se consideran rasterizadas
    ocr_min_chars: int = 50

    # AWS — compartido entre S3 y SQS
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_region: Optional[str] = None
    aws_s3_endpoint_url: Optional[str] = None  # para S3-compatible (MinIO, etc.)

    # SQS
    sqs_input_queue_url: Optional[str] = None
    sqs_output_queue_url: Optional[str] = None

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()

