"""Centralized configuration for the local OpenAI-compatible LLM backend."""
import os
from pydantic import BaseModel
from dotenv import load_dotenv


class Settings(BaseModel):
    base_url: str = "http://localhost:1234/v1"
    api_key: str = "lm-studio"
    model: str = "auto"
    chat_model: str = ""
    temperature: float = 0.0
    timeout: float = 300.0
    max_chars_per_chunk: int = 2200


def get_settings() -> Settings:
    """Load settings from .env and environment variables."""
    load_dotenv()
    return Settings(
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.getenv("LLM_API_KEY", "lm-studio"),
        model=os.getenv("LLM_MODEL", "auto"),
        chat_model=os.getenv("LLM_CHAT_MODEL", ""),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        timeout=float(os.getenv("LLM_TIMEOUT", "300")),
        max_chars_per_chunk=int(os.getenv("LLM_MAX_CHARS_PER_CHUNK", "2200")),
    )
