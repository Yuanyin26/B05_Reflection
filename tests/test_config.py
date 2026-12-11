"""Configuration precedence and boundaries, using temporary non-sensitive files."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from b05_reflection.config import RuntimeConfig


class ConfigurationChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="b05-config-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = self.root / "configs" / "example.toml"
        self.config.parent.mkdir()
        self.config.write_text(
            '[runtime]\ndata_root="../inputs"\nout_dir="../outputs"\nlog_level="DEBUG"\n',
            encoding="utf-8",
        )

    def load(self, **kwargs):
        options = {"data_root": None, "out_dir": None, "env": {}, "config_path": str(self.config)}
        return RuntimeConfig.load(**(options | kwargs))

    def test_relative_paths_resolve_from_configuration_directory(self):
        result = self.load()
        self.assertEqual(result.data_root, (self.root / "inputs").resolve())
        self.assertEqual(result.out_dir, (self.root / "outputs").resolve())
        self.assertEqual(result.log_level, "DEBUG")
        self.assertFalse(any(result.model.presence().values()))

    def test_environment_overrides_file_and_cli_overrides_environment(self):
        environment = {
            "DATA_ROOT": str(self.root / "env-input"),
            "OUTPUT_DIR": str(self.root / "env-output"),
            "B05_LOG_LEVEL": "WARNING",
        }
        result = self.load(env=environment)
        self.assertEqual(result.data_root, (self.root / "env-input").resolve())
        self.assertEqual(result.out_dir, (self.root / "env-output").resolve())
        self.assertEqual(result.log_level, "WARNING")
        result = self.load(env=environment, data_root=str(self.root / "cli-input"), out_dir=str(self.root / "cli-output"), log_level="ERROR")
        self.assertEqual(result.data_root, (self.root / "cli-input").resolve())
        self.assertEqual(result.out_dir, (self.root / "cli-output").resolve())
        self.assertEqual(result.log_level, "ERROR")

    def test_empty_environment_uses_file_settings(self):
        result = self.load(env={"DATA_ROOT": "", "OUTPUT_DIR": "", "B05_LOG_LEVEL": ""})
        self.assertEqual(result.data_root, (self.root / "inputs").resolve())
        self.assertEqual(result.log_level, "DEBUG")

    def test_invalid_or_sensitive_configuration_is_rejected(self):
        cases = [
            '[model]\napi_key="not-a-real-key"\n',
            '[runtime]\napi_key="not-a-real-key"\n',
            '[runtime]\ndata_root=12\n',
            '[runtime]\nout_dir=""\n',
            '[runtime]\nlog_level="unknown"\n',
            '[runtime\n',
        ]
        for content in cases:
            with self.subTest(content=content):
                self.config.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.load()

    def test_file_configuration_cannot_write_under_input_directory(self):
        self.config.write_text('[runtime]\ndata_root="../inputs"\nout_dir="../inputs/output"\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.load()

    def test_output_cannot_be_an_ancestor_of_inputs(self):
        with self.assertRaises(ValueError):
            self.load(data_root=str(self.root / "inputs"), out_dir=str(self.root))

    def test_explicit_env_file_is_literal_and_process_environment_wins(self):
        env_file = self.root / "local.env"
        env_file.write_text(
            'LLM_API_KEY="file-key#=sentinel"\nLLM_MODEL=file-model\nLLM_BASE_URL=https://example.invalid/v1\n',
            encoding="utf-8",
        )
        result = self.load(env_file=str(env_file), env={"LLM_MODEL": "process-model", "LLM_API_KEY": ""})
        self.assertEqual(result.model.api_key, "file-key#=sentinel")
        self.assertEqual(result.model.model, "process-model")
        self.assertNotIn("file-key", repr(result))
        self.assertFalse(any(self.load().model.presence().values()))

    def test_bad_env_file_does_not_echo_sensitive_values(self):
        env_file = self.root / "bad.env"
        env_file.write_text('LLM_API_KEY="private-sentinel\n', encoding="utf-8")
        with self.assertRaises(ValueError) as error:
            self.load(env_file=str(env_file))
        self.assertNotIn("private-sentinel", str(error.exception))

    def test_baseline_generation_settings_are_checked(self):
        for settings in [
            'temperature=true', 'temperature=3.0', 'temperature=nan',
            'max_tokens=0', 'max_tokens=1.5', 'max_tokens=true',
            'timeout_seconds=0', 'timeout_seconds=inf', 'api_key="sentinel"',
        ]:
            with self.subTest(settings=settings):
                self.config.write_text('[baseline]\n' + settings + '\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.load()

    def test_reflection_budgets_are_checked(self):
        for setting in [
            'max_rounds=-1', 'max_rounds=true', 'max_llm_calls=0', 'max_llm_calls=1.5',
            'time_budget_seconds=0', 'time_budget_seconds=nan', 'max_no_progress=0',
            'history_window=-1', 'api_key="sentinel"',
        ]:
            with self.subTest(setting=setting):
                self.config.write_text('[reflection]\n' + setting + '\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.load()

    def test_provider_options_reject_ambiguous_or_invalid_settings(self):
        for environment in [
            {"LLM_JSON_MODE": "yes"},
            {"LLM_THINKING_MODE": "unknown"},
            {"LLM_JSON_MODE": "1", "LLM_USE_JSON_SCHEMA": "1"},
            {"LLM_THINKING_MODE": "disabled", "LLM_ENABLE_THINKING": "0"},
        ]:
            with self.subTest(environment=environment):
                with self.assertRaises(ValueError):
                    self.load(env=environment)


if __name__ == "__main__":
    unittest.main()
