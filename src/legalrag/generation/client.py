"""OpenRouter chat-completion client with configurable model fallback."""

from __future__ import annotations

import os
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv


logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterError(RuntimeError):
    """Raised when OpenRouter generation fails for all configured models."""


class OpenRouterClient:
    """Minimal OpenRouter client with primary and fallback model support."""

    def __init__(
        self,
        config: dict[str, Any],
        api_key: str | None = None,
        http_client: Any | None = None,
        timeout: float = 60.0,
    ) -> None:
        load_dotenv(Path(__file__).resolve().parents[3] / ".env")
        generation = config.get("generation", {})
        if generation.get("provider", "openrouter") != "openrouter":
            raise ValueError("OpenRouterClient requires provider='openrouter'.")

        self.primary_model = generation.get("model", "")
        self.fallback_model = generation.get("fallback_model", "")
        self.temperature = float(generation.get("temperature", 0.2))
        self.max_tokens = int(generation.get("max_tokens", 1024))
        self.api_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        self.retry_rounds = max(0, min(1, int(generation.get("retry_rounds", 0))))
        self._owns_client = http_client is None
        self.http_client = http_client or httpx.Client(timeout=timeout)

        if not self.primary_model:
            raise ValueError("generation.model must be configured.")

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate text, trying the fallback model if the primary fails."""
        if not self.api_key:
            logger.warning("OpenRouter API key is missing.")
            raise OpenRouterError(
                "OPENROUTER_API_KEY is missing. Set it as an environment variable."
            )
        if not messages:
            raise ValueError("messages must contain at least one message.")

        models = [self.primary_model]
        if self.fallback_model and self.fallback_model != self.primary_model:
            models.append(self.fallback_model)

        errors: list[str] = []
        retryable = False
        for model in models + models * self.retry_rounds:
            if len(errors) >= len(models):
                if not retryable:
                    break
                time.sleep(1)
            payload = {
                "model": model,
                "messages": messages,
                "temperature": (
                    self.temperature if temperature is None else temperature
                ),
                "max_completion_tokens": self.max_tokens if max_tokens is None else max_tokens,
                "reasoning": {
                    "max_tokens": 512,
                    "exclude": True,
                },
            }
            try:
                response = self.http_client.post(
                    OPENROUTER_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                choices = data.get("choices")

                if not isinstance(choices, list) or not choices:
                    raise ValueError("OpenRouter returned no choices.")

                choice = choices[0]
                if not isinstance(choice, dict):
                    raise ValueError("OpenRouter returned an invalid choice.")

                message = choice.get("message")
                if not isinstance(message, dict):
                    raise ValueError("OpenRouter returned an invalid message.")

                content = message.get("content")

                
                if not isinstance(content, str) or not content.strip():
                    finish_reason = choice.get("finish_reason") or "not provided"
                    reasoning = message.get("reasoning")
                    reasoning_chars = (
                        len(reasoning) if isinstance(reasoning, str) else 0
                    )
                    raise ValueError(
                        "Empty or non-text content "
                        f"(finish_reason={finish_reason}, "
                        f"reasoning_chars={reasoning_chars})."
                    )

                finish_reason = choice.get("finish_reason")
                if finish_reason in {"length", "content_filter", "error", "tool_calls", "function_call"}:
                    raise ValueError("Incomplete completion")

                answer = content.strip()
                # Legal answers must be final prose, not a planning transcript.
                # Do not apply this contract to generic client calls.
                legal_prompt = any(m.get("role") == "system" and "LegalRAG" in m.get("content", "") for m in messages)
                if legal_prompt:
                    if not re.match(r"^(?:#{1,6}\s+)?(?:\*\*)?Answer(?:\*\*)?(?:\s|:|$)", answer, re.I):
                        raise ValueError("Missing final answer heading")
                    if re.search(r"(?:source_doc\s*:|document summary\s*:|\bcategory\s*:\s*(?:constitution|judgments|acts)\b|<think>|</think>)", answer, re.I):
                        raise ValueError("Raw metadata or reasoning in answer")
                return answer

            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                retryable = retryable or status in {408, 429, 500, 502, 503, 504} or isinstance(exc, httpx.TransportError)
                reason = f"HTTP {status}" if status is not None else type(exc).__name__
                # Do not log response bodies, headers, prompts, or credentials.
                if isinstance(exc, ValueError) and str(exc).startswith("Empty or non-text content"):
                    reason += " (finish_reason=length)" if "finish_reason=length" in str(exc) else " (empty content)"
                if isinstance(exc, ValueError) and str(exc) in {"Incomplete completion", "Missing final answer heading", "Raw metadata or reasoning in answer"}:
                    reason = str(exc)
                errors.append(f"{model}: {reason}")
                logger.warning("OpenRouter model %s failed: %s", model, reason)
                if status in {401, 403}:
                    break

        raise OpenRouterError(
            "Generation failed for all configured models. " + " | ".join(errors)
        )

    def close(self) -> None:
        """Close the HTTP client if this instance created it."""
        if self._owns_client:
            self.http_client.close()

    def __enter__(self) -> "OpenRouterClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

        




        
