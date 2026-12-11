"""Exercise the actual Bash entry against a local gateway, with no paid API calls."""

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from b05_reflection.config import RuntimeConfig
from helpers import model, plan, candidate, verifier


def bash_executable():
    if os.name != "nt":
        return shutil.which("bash")
    # Git may be installed through Scoop rather than under Program Files.
    git = shutil.which("git")
    if git:
        result = subprocess.run([git, "--exec-path"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            for parent in Path(result.stdout.strip()).parents:
                for relative in ("bin/bash.exe", "usr/bin/bash.exe"):
                    path = parent / relative
                    if path.is_file():
                        return str(path)
    return None


class Gateway(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append({"body": body, "authorization": self.headers.get("Authorization")})
        if not self.server.replies:
            self.send_error(500, "Unexpected extra request")
            return
        response = self.server.replies.pop(0)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({
            "model": "injected-test-model",
            "choices": [{"message": {"content": json.dumps(response)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }).encode("utf-8"))


class SubmissionEntryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bash = bash_executable()
        if cls.bash is None:
            raise unittest.SkipTest("Bash unavailable; this entry test runs on Linux CI")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        cls.thread = threading.Thread(target=lambda: cls.server.serve_forever(poll_interval=.01), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="b05-submission-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = self.root / "input"
        self.inputs.mkdir()
        (self.inputs / "case.json").write_text('{"P":[[0.6,0.9],[0.9,0.6]],"v":[100,100]}', encoding="utf-8")
        self.output = self.root / "output"
        self.initial = self.root / "initial"
        self.initial.mkdir()
        (self.initial / "case.json").write_text('{"results":[1,2]}', encoding="utf-8")
        binary = self.root / "bin"
        binary.mkdir()
        wrapper = binary / "python3"
        wrapper.write_text('#!/bin/sh\nexec "$B05_TEST_PYTHON" "$@"\n', encoding="utf-8", newline="\n")
        wrapper.chmod(0o755)
        self.environment = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
        self.environment.update({
            "PATH": str(binary) + os.pathsep + os.environ.get("PATH", ""),
            "B05_TEST_PYTHON": Path(sys.executable).as_posix(),
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "NO_PROXY": "127.0.0.1,localhost",
            "DATA_ROOT": self.inputs.as_posix(), "OUTPUT_DIR": self.output.as_posix(),
            "LLM_BASE_URL": f"http://127.0.0.1:{self.server.server_port}/v1",
            "LLM_API_KEY": "submission-test-sentinel", "LLM_MODEL": "injected-test-model",
        })
        self.server.requests = []
        self.server.replies = [
            model(),
            plan(candidates=[candidate({"results": [2, 1]})]),
            plan(decision="stop"),
        ]

    def invoke(self, *, extra_env=None, arguments=(), import_baseline=True, expected_returncode=0):
        result = subprocess.run(
            [self.bash, (ROOT / "run.sh").as_posix(), "--task", "all", "--test",
             "--out-dir", self.output.as_posix(), *(["--initial-solution-root", self.initial.as_posix()] if import_baseline else []), *arguments],
            cwd=self.root, env=self.environment | (extra_env or {}),
            capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(result.returncode, expected_returncode, result.stdout + result.stderr)
        return json.loads((self.output / "adaptive_report.json").read_text(encoding="utf-8"))

    def test_official_style_entry_loads_current_profile_and_writes_both_outputs(self):
        report = self.invoke()
        measured = RuntimeConfig.load(None, None, env={}, config_path=str(ROOT / "configs/submission.toml"))
        self.assertEqual(report["settings"], asdict(measured.reflection))
        self.assertEqual(len(self.server.requests), 3)
        for request in self.server.requests:
            body = request["body"]
            self.assertEqual(body["max_tokens"], measured.baseline.max_tokens)
            self.assertEqual(body["temperature"], measured.baseline.temperature)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertFalse(body["enable_thinking"])
            self.assertEqual(body["model"], self.environment["LLM_MODEL"])
            self.assertEqual(request["authorization"], "Bearer " + self.environment["LLM_API_KEY"])
        self.assertEqual(json.loads((self.output / "norethink/case.json").read_text()), {"results": [1, 2]})
        self.assertEqual(json.loads((self.output / "rethink/case.json").read_text()), {"results": [2, 1]})
        self.assertTrue(verifier.verify(self.output, self.inputs)["passed"])

    def test_initial_analysis_failure_keeps_valid_outputs_in_both_competition_directories(self):
        self.server.replies = [{"wrong_schema": True}, {"wrong_schema": True}]
        report = self.invoke(expected_returncode=1)
        self.assertEqual(report["cases"][0]["status"], "partial")
        for folder in ("norethink", "rethink"):
            self.assertEqual(json.loads((self.output / folder / "case.json").read_text()), {"results": [1, 2]})
        self.assertTrue(verifier.verify(self.output, self.inputs)["passed"])

    def test_injected_schema_and_thinking_options_take_precedence(self):
        self.invoke(extra_env={"LLM_USE_JSON_SCHEMA": "1", "LLM_ENABLE_THINKING": "1"})
        body = self.server.requests[0]["body"]
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertTrue(body["enable_thinking"])

    def test_explicit_config_and_disabled_json_override_submission_defaults(self):
        config = self.root / "override.toml"
        config.write_text('[baseline]\nmax_tokens=1536\n[reflection]\nmax_rounds=1\n', encoding="utf-8")
        report = self.invoke(extra_env={"LLM_JSON_MODE": "0"}, arguments=["--config", config.as_posix()])
        self.assertEqual(report["settings"]["max_rounds"], 1)
        self.assertEqual(len(self.server.requests), 2)
        self.assertEqual(self.server.requests[0]["body"]["max_tokens"], 1536)
        self.assertNotIn("response_format", self.server.requests[0]["body"])

    def test_explicit_env_file_controls_provider_flags_without_shell_overrides(self):
        env_file = self.root / "provider.env"
        env_file.write_text('LLM_USE_JSON_SCHEMA=1\nLLM_ENABLE_THINKING=1\nLLM_JSON_MODE=0\n', encoding="utf-8")
        self.invoke(arguments=["--env-file", env_file.as_posix()])
        body = self.server.requests[0]["body"]
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertTrue(body["enable_thinking"])

    def test_submission_profile_contains_only_non_sensitive_generation_and_budget_settings(self):
        submission = RuntimeConfig.load(None, None, env={}, config_path=str(ROOT / "configs/submission.toml"))
        self.assertEqual(submission.reflection.max_rounds, 3)
        self.assertEqual(submission.reflection.max_llm_calls, 10)
        self.assertEqual(submission.reflection.time_budget_seconds, 180)
        self.assertFalse(any(submission.model.presence().values()))

    def test_default_baseline_is_numerical_and_needs_no_model_request(self):
        report = self.invoke(arguments=["--mode", "baseline"], import_baseline=False)
        self.assertFalse(self.server.requests)
        result = report["cases"][0]["result"]
        self.assertEqual(result["initial_value"], 180)
        self.assertIn("three fixed greedy", report["cases"][0]["baseline_source"]["method"])


if __name__ == "__main__":
    unittest.main()
