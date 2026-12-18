"""RECONSTRUCTED explicit Chat Completions adapter; not the historical API contract."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any

import httpx

from news_rag_reconstruction.natural_dates import DateInterpretationError, parse_json_object
from news_rag_reconstruction.search_models import bounded_integer, required_text


class DateModelError(RuntimeError):
    """Model call failed; messages deliberately omit server content and credentials."""


@dataclass(frozen=True, slots=True)
class ChatDateConfig:
    endpoint: str
    model: str
    timeout_seconds: float
    max_response_bytes: int
    max_output_tokens: int
    api_key_env: str | None = None
    temperature: float | None = None

    def __post_init__(self) -> None:
        required_text(self.endpoint, "endpoint")
        required_text(self.model, "model")
        try:
            url = httpx.URL(self.endpoint)
        except httpx.InvalidURL:
            raise ValueError("endpoint must be an absolute HTTP URL") from None
        if (
            url.scheme not in ("http", "https")
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("endpoint must be an HTTP URL without credentials, query or fragment")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not isfinite(self.timeout_seconds)
            or not 0 < self.timeout_seconds <= 120
        ):
            raise ValueError("timeout_seconds must be finite and within (0, 120]")
        bounded_integer(self.max_response_bytes, "max_response_bytes", 1024 * 1024)
        bounded_integer(self.max_output_tokens, "max_output_tokens", 4096)
        if self.api_key_env is not None and (
            not isinstance(self.api_key_env, str)
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env) is None
        ):
            raise ValueError("api_key_env must be an environment variable name")
        if self.temperature is not None and (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not isfinite(self.temperature)
            or not 0 <= self.temperature <= 2
        ):
            raise ValueError("temperature must be finite and within [0, 2]")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ChatDateConfig":
        return cls(**dict(values))


class HttpDateModel:
    """Caller owns the client; no server launch, model download, retry or fallback."""

    def __init__(
        self, client: httpx.Client, config: ChatDateConfig, api_key: str | None = None
    ) -> None:
        if api_key is not None:
            required_text(api_key, "api_key")
            if not api_key.isascii() or any(ord(char) < 32 or ord(char) == 127 for char in api_key):
                raise ValueError("api_key must be a valid HTTP header value")
        self.client = client
        self.config = config
        self._api_key = api_key

    def complete(self, system: str, user: str, schema: Mapping[str, object]) -> str:
        body: dict[str, object] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "news_date_range", "strict": True, "schema": dict(schema)},
            },
            "stream": False,
            "max_completion_tokens": self.config.max_output_tokens,
        }
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature
        headers = {"Accept": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            with self.client.stream(
                "POST",
                self.config.endpoint,
                json=body,
                headers=headers,
                timeout=self.config.timeout_seconds,
                follow_redirects=False,
            ) as response:
                if response.status_code != 200:
                    raise DateModelError("date model returned an unsuccessful HTTP status")
                content = bytearray()
                for chunk in response.iter_bytes(chunk_size=8192):
                    if len(content) + len(chunk) > self.config.max_response_bytes:
                        raise DateModelError("date model response exceeds byte limit")
                    content.extend(chunk)
                values = parse_json_object(content.decode("utf-8"))
        except (httpx.HTTPError, UnicodeError, DateInterpretationError):
            raise DateModelError("date model request or response decoding failed") from None
        choices = values.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise DateModelError("date model must return one completion")
        choice = choices[0]
        if (
            not isinstance(choice, dict)
            or type(choice.get("index")) is not int
            or choice["index"] != 0
            or choice.get("finish_reason") != "stop"
        ):
            raise DateModelError("date model completion is incomplete")
        message = choice.get("message")
        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or message.get("refusal") is not None
            or message.get("tool_calls")
            or message.get("function_call") is not None
        ):
            raise DateModelError("date model completion is not usable assistant text")
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise DateModelError("date model completion has no text")
        return text
