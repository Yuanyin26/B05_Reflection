from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest

from helpers import ROOT
from b05_reflection.config import RuntimeConfig
from b05_reflection.llm import ChatClient, ModelRequestError

KEY = "unit-test-sentinel"


class Gateway(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        mode = self.server.mode
        if mode == "redirect":
            self.send_response(302)
            self.send_header("Location", "/unexpected")
            self.end_headers()
            return
        if mode == "error":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(KEY.encode())
            return
        self.send_response(200)
        self.end_headers()
        if mode == "malformed":
            self.wfile.write(b"invalid response")
            return
        self.wfile.write(json.dumps({"choices": [{"message": {"content": '{"ok":true}'}, "finish_reason": "length" if mode == "length" else "stop"}],
                                    "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}}).encode())


class ClientChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        cls.thread = threading.Thread(target=lambda: cls.server.serve_forever(poll_interval=.01), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def client(self, **flags):
        self.server.requests = []
        self.server.mode = "ok"
        config = RuntimeConfig.load(None, None, env={"LLM_API_KEY": KEY, "LLM_MODEL": "test-model",
            "LLM_BASE_URL": f"http://127.0.0.1:{self.server.server_port}/v1", **flags})
        return ChatClient(config.model, config.baseline)

    def test_client_sends_json_mode_and_returns_usage(self):
        client = self.client(LLM_JSON_MODE="1", LLM_ENABLE_THINKING="0")
        result = client.complete([{"role": "user", "content": "test"}], {"type": "object"})
        self.assertEqual(json.loads(result.text), {"ok": True})
        self.assertEqual(result.usage["total_tokens"], 5)
        self.assertEqual(self.server.requests[0]["response_format"], {"type": "json_object"})
        self.assertFalse(self.server.requests[0]["enable_thinking"])

    def test_gateway_errors_and_redirects_never_expose_response_body(self):
        client = self.client()
        for mode in ("error", "redirect", "malformed"):
            self.server.mode = mode
            with self.subTest(mode=mode), self.assertRaises(ModelRequestError) as caught:
                client.complete([{"role": "user", "content": "test"}], {"type": "object"})
            self.assertNotIn(KEY, str(caught.exception))

    def test_truncated_reply_is_rejected_and_billable_usage_retained(self):
        client = self.client()
        self.server.mode = "length"
        with self.assertRaises(ModelRequestError) as caught:
            client.complete([{"role": "user", "content": "test"}], {"type": "object"})
        self.assertEqual(caught.exception.completion.usage["total_tokens"], 5)
