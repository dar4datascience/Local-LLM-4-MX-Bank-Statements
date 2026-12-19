"""Shared OpenAI-compatible LLM client (LM Studio by default)."""
import json
import re
import time
from typing import TypeVar

import openai
from openai import OpenAI
from pydantic import BaseModel

from .config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)

_HINT = (
    "Is the local LLM server running? Start it with `lms server start` "
    "and load a model with `lms load <model>` (see LMSTUDIO_SETUP.md)."
)


class LLMConnectionError(RuntimeError):
    """Raised when the local OpenAI-compatible server is unreachable or unusable."""


class LLMTimeoutError(RuntimeError):
    """Raised when an LLM request exceeds the configured timeout."""


def get_client(settings: Settings | None = None) -> OpenAI:
    """Build an OpenAI client pointing at the configured local server."""
    settings = settings or get_settings()
    return OpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key or "lm-studio",
        timeout=settings.timeout,
    )


def resolve_model(
    client: OpenAI,
    requested_model: str | None = None,
    settings: Settings | None = None,
) -> str:
    """Resolve the model id to use.

    If the requested/configured model is "auto" or empty, query the server's
    loaded models and return the first non-embedding model id.
    """
    settings = settings or get_settings()
    model = (requested_model or settings.model or "").strip()

    if model and model.lower() != "auto":
        return model

    try:
        models = client.models.list()
    except (openai.APIConnectionError, openai.APITimeoutError) as e:
        raise LLMConnectionError(
            f"Cannot reach the LLM server at {settings.base_url}. {_HINT}"
        ) from e

    for m in models.data:
        if "embed" not in m.id.lower():
            return m.id

    raise LLMConnectionError(
        f"No model is loaded on the server at {settings.base_url}. "
        f"Load one with `lms load <model>` (e.g. `lms load qwen2.5-3b-instruct`)."
    )


def clean_json_text(raw: str) -> str:
    """Strip <think>...</think> blocks and markdown code fences from raw output."""
    text = _THINK_RE.sub("", raw).strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    return text


def extract_structured(
    messages: list[dict],
    response_model: type[T],
    model: str | None = None,
    temperature: float | None = None,
    client: OpenAI | None = None,
    settings: Settings | None = None,
) -> tuple[T, dict]:
    """Call the chat API requesting strict JSON Schema output, with fallback.

    Returns (parsed_model, metadata) where metadata has model, prompt_tokens,
    completion_tokens, elapsed_s.
    """
    settings = settings or get_settings()
    client = client or get_client(settings)
    resolved_model = resolve_model(client, model, settings)
    temp = settings.temperature if temperature is None else temperature

    json_schema_format = {
        "type": "json_schema",
        "json_schema": {
            "name": response_model.__name__,
            "strict": True,
            "schema": response_model.model_json_schema(),
        },
    }

    started = time.monotonic()
    try:
        try:
            response = client.chat.completions.create(
                model=resolved_model,
                messages=messages,
                temperature=temp,
                response_format=json_schema_format,
            )
        except openai.BadRequestError:
            # Server does not support json_schema; retry as plain chat and
            # parse/validate the JSON ourselves.
            response = client.chat.completions.create(
                model=resolved_model,
                messages=messages,
                temperature=temp,
            )
    except openai.APITimeoutError as e:
        raise LLMTimeoutError(
            f"LLM request to {settings.base_url} timed out "
            f"after {settings.timeout:.0f}s."
        ) from e
    except openai.APIConnectionError as e:
        raise LLMConnectionError(
            f"LLM request to {settings.base_url} failed. {_HINT}"
        ) from e

    elapsed = time.monotonic() - started
    raw = response.choices[0].message.content or ""
    cleaned = clean_json_text(raw)

    parsed_json = json.loads(cleaned)
    if isinstance(parsed_json, list) and "transactions" in response_model.model_fields:
        parsed_json = {"transactions": parsed_json}

    parsed = response_model.model_validate(parsed_json)

    usage = response.usage
    meta = {
        "model": resolved_model,
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
        "elapsed_s": round(elapsed, 2),
    }
    return parsed, meta


def chat_completion(
    messages: list[dict],
    model: str | None = None,
    temperature: float = 0.2,
    client: OpenAI | None = None,
    settings: Settings | None = None,
) -> str:
    """Plain chat completion used by the Shiny chat assistant."""
    settings = settings or get_settings()
    client = client or get_client(settings)
    requested = model or settings.chat_model or settings.model
    resolved_model = resolve_model(client, requested, settings)

    try:
        response = client.chat.completions.create(
            model=resolved_model,
            messages=messages,
            temperature=temperature,
        )
    except openai.APITimeoutError as e:
        raise LLMTimeoutError(
            f"LLM request to {settings.base_url} timed out "
            f"after {settings.timeout:.0f}s."
        ) from e
    except openai.APIConnectionError as e:
        raise LLMConnectionError(
            f"LLM request to {settings.base_url} failed. {_HINT}"
        ) from e

    text = response.choices[0].message.content or ""
    return _THINK_RE.sub("", text).strip()
