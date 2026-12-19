"""Unit tests for OpenAI-Compatible Streaming HTTP API Server (In-Memory Mock Streams)."""

import io
import json
import unittest

from stateroute.serve.api_server import OpenAIRequestHandler
import stateroute.serve.api_server as srv


class MockServer:
    def __init__(self):
        self.server_name = "localhost"
        self.server_port = 8000


class TestAPIServerInMemory(unittest.TestCase):
    def setUp(self):
        srv.GLOBAL_SCALE = "9b"
        srv.GLOBAL_DEVICE = "cpu"

    def _execute_request(self, method: str, path: str, body: dict = None) -> tuple:
        """Executes HTTP request through OpenAIRequestHandler via in-memory Byte streams."""
        body_bytes = json.dumps(body).encode("utf-8") if body is not None else b""
        raw_request = (
            f"{method} {path} HTTP/1.1\r\n"
            f"Host: localhost:8000\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body_bytes)}\r\n\r\n"
        ).encode("utf-8") + body_bytes

        rfile = io.BytesIO(raw_request)
        wfile = io.BytesIO()

        # Instantiate handler with mock socket
        class MockSocket:
            def __init__(self, rfile, wfile):
                self.rfile = rfile
                self.wfile = wfile

            def makefile(self, mode, *args, **kwargs):
                if "r" in mode:
                    return self.rfile
                return self.wfile

            def sendall(self, b):
                self.wfile.write(b)

            def getpeername(self):
                return ("127.0.0.1", 12345)

            def getsockname(self):
                return ("127.0.0.1", 8000)

        handler = OpenAIRequestHandler(
            MockSocket(rfile, wfile),
            ("127.0.0.1", 12345),
            MockServer(),
        )

        response_bytes = wfile.getvalue()
        # Parse status line and body
        parts = response_bytes.split(b"\r\n\r\n", 1)
        headers_part = parts[0].decode("utf-8")
        body_part = parts[1] if len(parts) > 1 else b""
        status_line = headers_part.splitlines()[0]

        return status_line, headers_part, body_part

    def test_health_check(self):
        status, headers, body = self._execute_request("GET", "/health")
        self.assertIn("200", status)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["model_scale"], "9b")

    def test_list_models(self):
        status, headers, body = self._execute_request("GET", "/v1/models")
        self.assertIn("200", status)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["object"], "list")
        self.assertEqual(data["data"][0]["id"], "stateroute-9b")

    def test_chat_completions_json(self):
        payload = {
            "model": "stateroute-9b",
            "messages": [{"role": "user", "content": "Explain StateRoute"}],
            "stream": False,
        }
        status, headers, body = self._execute_request("POST", "/v1/chat/completions", payload)
        self.assertIn("200", status)
        data = json.loads(body.decode("utf-8"))
        self.assertIn("choices", data)
        self.assertEqual(data["choices"][0]["message"]["role"], "assistant")
        print(f"\n[TestAPIServer] JSON response content: '{data['choices'][0]['message']['content'][:45]}...'")

    def test_chat_completions_streaming(self):
        payload = {
            "model": "stateroute-9b",
            "messages": [{"role": "user", "content": "Stream tokens"}],
            "stream": True,
        }
        status, headers, body = self._execute_request("POST", "/v1/chat/completions", payload)
        self.assertIn("200", status)
        self.assertIn("text/event-stream", headers)
        lines = [line for line in body.decode("utf-8").split("\n") if line.startswith("data: ")]
        self.assertGreater(len(lines), 3)
        self.assertEqual(lines[-1], "data: [DONE]")
        print(f"[TestAPIServer] Verified {len(lines)} streaming SSE chunks ending in [DONE]!")


if __name__ == "__main__":
    unittest.main()
