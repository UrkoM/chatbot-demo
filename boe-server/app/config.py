from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str
    model_name: str = "claude-opus-4-8"
    chunk_size_chars: int = 6000
    chunk_overlap_pages: int = 1
    max_concurrent_llm_calls: int = 10

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
