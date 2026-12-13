"""Small OpenAI-compatible Chat Completions client using the standard library."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .config import BaselineConfig, ModelConfig


class ModelRequestError(RuntimeError):
    """A sanitized model transport or response error."""

    def __init__(self, message, *, completion=None):
        super().__init__(message)
        # A length-limited reply is still evidence and has billable usage. Keep
        # only the validated text/counters, never credentials or gateway bodies.
        self.completion = completion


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
        started = time.monotonic()
        self.validate_configuration()
        timeout = self.generation.timeout_seconds
        if timeout_seconds is not None:
            timeout = min(timeout, timeout_seconds)
        parameters = json.dumps({
            "url": self.model.base_url.rstrip("/") + "/chat/completions",
            "body": json.dumps(self.payload(messages, schema), ensure_ascii=False),
            "headers": {"Content-Type": "application/json", "Authorization": "Bearer " + self.model.api_key},
            "timeout": max(.001, timeout),
        }, ensure_ascii=False).encode("utf-8")
        deadline = started + timeout
        if time.monotonic() >= deadline:
            raise ModelRequestError("Model request exceeded its wall-clock deadline")
        # A socket timeout restarts on each read and cannot bound DNS or a
        # trickling response. Isolate the entire exchange so expiry can stop
        # the work and close its sockets, rather than abandoning a live thread.
        try:
            with subprocess.Popen(
                [sys.executable, "-B", "-I", str(Path(__file__).with_name("_http_transport.py"))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as process:
                try:
                    data, error = process.communicate(parameters, timeout=max(.001, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise ModelRequestError("Model request exceeded its wall-clock deadline") from None
                except BaseException:
                    process.kill()
                    process.communicate()
                    raise
        except OSError:
            raise ModelRequestError("Model request failed or timed out; check gateway connectivity") from None
        if time.monotonic() > deadline:
            raise ModelRequestError("Model request exceeded its wall-clock deadline")
        if process.returncode == 2 and error.isdigit() and len(error) == 3:
            raise ModelRequestError(f"Model gateway returned HTTP {int(error)}; response body omitted")
        if process.returncode == 4 or len(data) > 4 * 1024 * 1024:
            raise ModelRequestError("Model response exceeds the size limit")
        if process.returncode:
            raise ModelRequestError("Model request failed or timed out; check gateway connectivity")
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
