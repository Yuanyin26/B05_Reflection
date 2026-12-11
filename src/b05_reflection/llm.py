"""Small OpenAI-compatible Chat Completions client using the standard library."""

from __future__ import annotations

import json
import socket
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import BaselineConfig, ModelConfig


class ModelRequestError(RuntimeError):
    """A sanitized model transport or response error."""

    def __init__(self, message, *, completion=None):
        super().__init__(message)
        # A length-limited reply is still evidence and has billable usage. Keep
        # only the validated text/counters, never credentials or gateway bodies.
        self.completion = completion


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Completion:
    text: str
    usage: dict[str, int | None]
    finish_reason: str | None = None
    model: str | None = None


class ChatClient:
    def __init__(self, model: ModelConfig, generation: BaselineConfig):
        self.model = model
        self.generation = generation
        self.opener = build_opener(NoRedirect())

    def validate_configuration(self) -> None:
        self.model.require_complete()
        try:
            url = urlsplit(self.model.base_url)
            invalid = (
                url.scheme not in {"http", "https"} or not url.hostname
                or url.username is not None or url.password is not None
                or bool(url.query) or bool(url.fragment)
            )
            _ = url.port
        except ValueError:
            invalid = True
        if invalid:
            raise ValueError("LLM_BASE_URL must be an HTTP(S) API base URL without credentials, query or fragment")

    def payload(self, messages: list[dict], schema: dict) -> dict:
        body = {
            "model": self.model.model or "<LLM_MODEL>",
            "messages": messages,
            "temperature": self.generation.temperature,
            "max_tokens": self.generation.max_tokens,
        }
        if self.model.use_json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "structured_result", "strict": True, "schema": schema},
            }
        elif self.model.json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.model.enable_thinking is not None:
            body["enable_thinking"] = self.model.enable_thinking
        if self.model.thinking_mode is not None:
            body["thinking"] = {"type": self.model.thinking_mode}
        return body

    def complete(self, messages: list[dict], schema: dict, *, timeout_seconds: float | None = None) -> Completion:
        self.validate_configuration()
        request = Request(
            self.model.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(self.payload(messages, schema), ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.model.api_key},
            method="POST",
        )
        try:
            timeout = self.generation.timeout_seconds
            if timeout_seconds is not None:
                timeout = min(timeout, max(0.001, timeout_seconds))
            with self.opener.open(request, timeout=timeout) as response:
                data = response.read(4 * 1024 * 1024 + 1)
        except HTTPError as exc:
            code = exc.code
            exc.close()
            raise ModelRequestError(f"Model gateway returned HTTP {code}; response body omitted") from None
        except (URLError, TimeoutError, socket.timeout, OSError):
            raise ModelRequestError("Model request failed or timed out; check gateway connectivity") from None
        if len(data) > 4 * 1024 * 1024:
            raise ModelRequestError("Model response exceeds the size limit")
        try:
            document = json.loads(data.decode("utf-8"))
            choice = document["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError
            usage = document.get("usage") or {}
            if not isinstance(usage, dict):
                usage = {}
            counters = {
                name: usage[name] if type(usage.get(name)) is int and usage[name] >= 0 else None
                for name in ("prompt_tokens", "completion_tokens", "total_tokens")
            }
            finish_reason = choice.get("finish_reason")
            if finish_reason is not None and not isinstance(finish_reason, str):
                finish_reason = None
        except (UnicodeError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ModelRequestError("Model gateway returned an invalid Chat Completions response") from None
        returned_model = document.get("model")
        completion = Completion(
            text=text, usage=counters, finish_reason=finish_reason,
            model=returned_model if isinstance(returned_model, str) else None,
        )
        if finish_reason == "length":
            raise ModelRequestError("Model response reached its token limit", completion=completion)
        return completion
