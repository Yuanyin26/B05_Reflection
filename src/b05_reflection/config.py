"""Non-sensitive TOML settings plus environment-only model configuration."""

from __future__ import annotations

import os
import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


def runtime_file(path: str | None) -> tuple[dict[str, str], dict, dict, Path | None]:
    if path is None:
        return {}, {}, {}, None
    source = Path(path).resolve()
    with source.open("rb") as handle:
        document = tomllib.load(handle)
    if set(document) - {"runtime", "baseline", "reflection"}:
        raise ValueError("Only [runtime], [baseline] and [reflection] tables are supported; model credentials must use LLM_* variables")
    settings = document.get("runtime", {})
    allowed = {"data_root", "out_dir", "log_level"}
    if not isinstance(settings, dict) or set(settings) - allowed:
        raise ValueError("Runtime configuration supports only data_root, out_dir and log_level")
    if any(not isinstance(value, str) or not value.strip() for value in settings.values()):
        raise ValueError("Runtime configuration values must be non-empty strings")
    baseline = document.get("baseline", {})
    if not isinstance(baseline, dict) or set(baseline) - {"temperature", "max_tokens", "timeout_seconds"}:
        raise ValueError("Baseline settings support only temperature, max_tokens and timeout_seconds")
    reflection = document.get("reflection", {})
    if not isinstance(reflection, dict) or set(reflection) - set(ReflectionConfig.__dataclass_fields__):
        raise ValueError("Unsupported reflection configuration setting")
    return settings, baseline, reflection, source.parent


def environment_file(path: str | None) -> dict[str, str]:
    """Read an explicitly selected dotenv file as literals, without shell execution."""
    if path is None:
        return {}
    result = {}
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, separator, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"Invalid environment-file entry at line {number}")
        if value.startswith(("'", '"')):
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f"Unmatched environment-file quote at line {number}")
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        result[name] = value
    return result


def runtime_path(
    explicit: str | None,
    environment: str | None,
    configured: str | None,
    directory: Path | None,
    default: str,
) -> Path:
    if explicit:
        return Path(explicit).resolve()
    if environment and environment.strip():
        return Path(environment).resolve()
    if configured is not None:
        path = Path(configured)
        if not path.is_absolute() and directory is not None:
            path = directory / path
        return path.resolve()
    return Path(default).resolve()


def optional_flag(env: Mapping[str, str], name: str) -> bool | None:
    value = env.get(name, "").strip()
    if not value:
        return None
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


@dataclass(frozen=True)
class ModelConfig:
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)
    model: str = field(repr=False)
    use_json_schema: bool | None = None
    enable_thinking: bool | None = None
    json_mode: bool | None = None
    thinking_mode: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> ModelConfig:
        result = cls(
            base_url=env.get("LLM_BASE_URL", "").strip(),
            api_key=env.get("LLM_API_KEY", ""),
            model=env.get("LLM_MODEL", "").strip(),
            use_json_schema=optional_flag(env, "LLM_USE_JSON_SCHEMA"),
            enable_thinking=optional_flag(env, "LLM_ENABLE_THINKING"),
            json_mode=optional_flag(env, "LLM_JSON_MODE"),
            thinking_mode=env.get("LLM_THINKING_MODE", "").strip() or None,
        )
        if result.thinking_mode not in {None, "enabled", "disabled"}:
            raise ValueError("LLM_THINKING_MODE must be enabled or disabled")
        if result.enable_thinking is not None and result.thinking_mode is not None:
            raise ValueError("Set only one of LLM_ENABLE_THINKING and LLM_THINKING_MODE")
        if result.use_json_schema and result.json_mode:
            raise ValueError("Set only one of LLM_USE_JSON_SCHEMA and LLM_JSON_MODE to 1")
        return result

    def presence(self) -> dict[str, bool]:
        return {
            "LLM_BASE_URL": bool(self.base_url),
            "LLM_API_KEY": bool(self.api_key.strip()),
            "LLM_MODEL": bool(self.model),
        }

    def require_complete(self) -> None:
        missing = [name for name, present in self.presence().items() if not present]
        if missing:
            raise ValueError("Missing model configuration: " + ", ".join(missing))
        if "\n" in self.api_key or "\r" in self.api_key:
            raise ValueError("LLM_API_KEY must be a single line")


@dataclass(frozen=True)
class BaselineConfig:
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 120.0

    @classmethod
    def from_settings(cls, settings: Mapping) -> BaselineConfig:
        result = cls(**settings)
        if isinstance(result.temperature, bool) or not isinstance(result.temperature, (int, float)):
            raise ValueError("Baseline temperature must be a number between 0 and 2")
        if not math.isfinite(result.temperature) or not 0 <= result.temperature <= 2:
            raise ValueError("Baseline temperature must be a number between 0 and 2")
        if type(result.max_tokens) is not int or result.max_tokens <= 0:
            raise ValueError("Baseline max_tokens must be a positive integer")
        if isinstance(result.timeout_seconds, bool) or not isinstance(result.timeout_seconds, (int, float)):
            raise ValueError("Baseline timeout_seconds must be a positive number")
        if not math.isfinite(result.timeout_seconds) or result.timeout_seconds <= 0:
            raise ValueError("Baseline timeout_seconds must be a positive number")
        return result


@dataclass(frozen=True)
class ReflectionConfig:
    max_rounds: int = 3
    max_decision_steps: int = 3
    max_llm_calls: int = 7
    time_budget_seconds: float = 180.0
    max_no_progress: int = 2
    history_window: int = 2
    candidates_per_round: int = 1
    max_verifications_per_round: int = 2
    max_tool_calls: int = 6
    max_environment_calls: int = 24
    replan_after_failures: int = 2
    active_verification: bool = True
    global_replanning: bool = True
    target_score: float | None = None
    max_case_tokens: int | None = None
    max_batch_tokens: int | None = None
    knowledge_graph: bool = False

    @classmethod
    def from_settings(cls, settings: Mapping) -> ReflectionConfig:
        result = cls(**settings)
        for name in ("max_rounds", "max_decision_steps", "max_llm_calls", "max_no_progress", "history_window", "max_verifications_per_round",
                     "max_tool_calls", "max_environment_calls", "replan_after_failures", "candidates_per_round"):
            value = getattr(result, name)
            minimum = 0 if name in {"max_rounds", "history_window", "max_verifications_per_round", "max_tool_calls"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"Reflection {name} must be an integer >= {minimum}")
        value = result.time_budget_seconds
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Reflection time_budget_seconds must be a positive finite number")
        if result.candidates_per_round > 8:
            raise ValueError("Reflection candidates_per_round must be <= 8")
        if result.max_decision_steps > 8:
            raise ValueError("Reflection max_decision_steps must be <= 8")
        for name in ("max_case_tokens", "max_batch_tokens"):
            limit = getattr(result, name)
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValueError(f"Reflection {name} must be a positive integer")
        for name in ("active_verification", "global_replanning", "knowledge_graph"):
            if type(getattr(result, name)) is not bool:
                raise ValueError(f"Reflection {name} must be a boolean")
        value = result.target_score
        if value is not None and (type(value) not in (float, int) or not math.isfinite(value) or value < 0):
            raise ValueError("Reflection target_score must be a nonnegative finite number")
        return result


@dataclass(frozen=True)
class RuntimeConfig:
    data_root: Path
    out_dir: Path
    model: ModelConfig
    log_level: str = "INFO"
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    reflection: ReflectionConfig = field(default_factory=ReflectionConfig)

    @classmethod
    def load(
        cls,
        data_root: str | None,
        out_dir: str | None,
        env: Mapping[str, str] | None = None,
        config_path: str | None = None,
        log_level: str | None = None,
        env_file: str | None = None,
    ) -> RuntimeConfig:
        process = os.environ if env is None else env
        source = environment_file(env_file)
        source.update({name: value for name, value in process.items() if value.strip()})
        settings, baseline, reflection, directory = runtime_file(config_path)
        inputs = runtime_path(data_root, source.get("DATA_ROOT"), settings.get("data_root"), directory, "/input")
        outputs = runtime_path(out_dir, source.get("OUTPUT_DIR"), settings.get("out_dir"), directory, "/output")
        level = (log_level or source.get("B05_LOG_LEVEL", "").strip() or settings.get("log_level", "INFO")).strip().upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Log level must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
        if outputs.is_relative_to(inputs) or inputs.is_relative_to(outputs):
            raise ValueError("Input and output directories must not overlap")
        return cls(
            inputs, outputs, ModelConfig.from_env(source), level,
            BaselineConfig.from_settings(baseline), ReflectionConfig.from_settings(reflection),
        )
