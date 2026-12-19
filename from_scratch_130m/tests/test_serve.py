"""Unit tests for StateRoute-130M OpenAI-Compatible HTTP API Server (In-Memory Mock Streams)."""

import io
import json
import unittest

from from_scratch_130m.serve import OpenAI130MRequestHandler
import from_scratch_130m.serve as srv


class MockServer:
    def __init__(self):
        self.server_name = "localhost"
        self.server_port = 8000


class Test130MAPIServerInMemory(unittest.TestCase):
    def setUp(self):
        srv.GLOBAL_DEVICE = "cpu"

    def _execute_request(self, method: str, path: str, body: dict = None) -> tuple:
        """Executes HTTP request through OpenAI130MRequestHandler via in-memory Byte streams."""
        body_bytes = json.dumps(body).encode("utf-8") if body is not None else b""
        raw_request = (
            f"{method} {path} HTTP/1.1\r\n"
            f"Host: localhost:8000\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body_bytes)}\r\n\r\n"
        ).encode("utf-8") + body_bytes

        rfile = io.BytesIO(raw_request)
        wfile = io.BytesIO()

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

        OpenAI130MRequestHandler(
            MockSocket(rfile, wfile),
            ("127.0.0.1", 12345),
            MockServer(),
        )

        wfile.seek(0)
        response_bytes = wfile.read()

        header_part, _, body_part = response_bytes.partition(b"\r\n\r\n")
        status_line = header_part.split(b"\r\n")[0].decode("utf-8")
        status_code = int(status_line.split(" ")[1])

        return status_code, body_part.decode("utf-8", errors="replace")

    def test_health_endpoint(self):
        code, body = self._execute_request("GET", "/health")
        self.assertEqual(code, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["model"], "stateroute-130m")
        self.assertEqual(data["parameters"], "129,906,876")

    def test_models_endpoint(self):
        code, body = self._execute_request("GET", "/v1/models")
        self.assertEqual(code, 200)
        data = json.loads(body)
        self.assertEqual(data["object"], "list")
        self.assertEqual(data["data"][0]["id"], "stateroute-130m")

    def test_chat_completions_non_streaming(self):
        body = {
            "model": "stateroute-130m",
            "messages": [{"role": "user", "content": "Explain 0-D persistent homology"}],
            "stream": False,
            "max_tokens": 10,
        }
        code, resp = self._execute_request("POST", "/v1/chat/completions", body)
        self.assertEqual(code, 200)
        data = json.loads(resp)
        self.assertIn("choices", data)
        content = data["choices"][0]["message"]["content"]
        self.assertTrue(len(content) > 0)
        self.assertIn("StateRoute-130M", content)

    def test_chat_completions_streaming(self):
        body = {
            "model": "stateroute-130m",
            "messages": [{"role": "user", "content": "Stream response"}],
            "stream": True,
            "max_tokens": 8,
        }
        code, resp = self._execute_request("POST", "/v1/chat/completions", body)
        self.assertEqual(code, 200)
        self.assertIn("data: [DONE]", resp)
        self.assertIn("chat.completion.chunk", resp)


if __name__ == "__main__":
    unittest.main()
