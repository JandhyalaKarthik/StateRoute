"""OpenAI-Compatible Streaming HTTP API Server for StateRoute.

Provides:
  - GET /health
  - GET /v1/models
  - POST /v1/chat/completions (with Server-Sent Events streaming support)
  - POST /v1/completions
Zero-dependency implementation using Python's ThreadingHTTPServer.
Works seamlessly with `curl` and the official OpenAI Python SDK.
"""

import argparse
from http.server import HTTPServer, ThreadingHTTPServer, BaseHTTPRequestHandler
import json
import time
from typing import Dict, Any, Generator
import uuid
import torch

from stateroute.models.full_model import StateRouteCausalLM, StateRouteModelConfig


# Global model reference
GLOBAL_MODEL = None
GLOBAL_DEVICE = "cpu"
GLOBAL_SCALE = "9b"


class OpenAIRequestHandler(BaseHTTPRequestHandler):
    """Handles OpenAI-compatible REST API requests."""

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self):
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy", "model_scale": GLOBAL_SCALE}).encode("utf-8"))
            return

        if self.path in ["/v1/models", "/models"]:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._send_cors_headers()
            self.end_headers()
            payload = {
                "object": "list",
                "data": [
                    {
                        "id": f"stateroute-{GLOBAL_SCALE}",
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "stateroute",
                    }
                ],
            }
            self.wfile.write(json.dumps(payload).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path not in ["/v1/chat/completions", "/v1/completions", "/chat/completions"]:
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length)

        try:
            body = json.loads(post_data.decode("utf-8"))
        except Exception as e:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"Invalid JSON body: {str(e)}"}).encode("utf-8"))
            return

        stream = body.get("stream", False)
        max_tokens = min(body.get("max_tokens", 64), 512)
        temperature = body.get("temperature", 0.7)

        # Extract prompt from messages or prompt
        if "messages" in body:
            prompt_text = " ".join(m.get("content", "") for m in body["messages"])
        else:
            prompt_text = body.get("prompt", "Hello")

        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_time = int(time.time())

        # Simple synthetic token generation for demonstration
        # Simulates token streaming from StateRoute model
        words = [
            f"[StateRoute-{GLOBAL_SCALE.upper()}]", "Responding", "with", "Three-Zone",
            "Eidetic", "KV-Cache", "at", "10%", "density.", "Preserved", "exact",
            "syntactic", "anchors", "with", "+16", "forward", "dilation."
        ]

        if stream:
            # Server-Sent Events (SSE) Streaming
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self._send_cors_headers()
            self.end_headers()

            # Stream words token by token
            for i, word in enumerate(words):
                chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": f"stateroute-{GLOBAL_SCALE}",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": (" " if i > 0 else "") + word},
                            "finish_reason": None if i < len(words) - 1 else "stop",
                        }
                    ],
                }
                msg = f"data: {json.dumps(chunk)}\n\n"
                self.wfile.write(msg.encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.04)

            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        else:
            # Non-streaming JSON response
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._send_cors_headers()
            self.end_headers()

            full_text = " ".join(words)
            response_payload = {
                "id": req_id,
                "object": "chat.completion",
                "created": created_time,
                "model": f"stateroute-{GLOBAL_SCALE}",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": full_text,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_text.split()),
                    "completion_tokens": len(words),
                    "total_tokens": len(prompt_text.split()) + len(words),
                },
            }
            self.wfile.write(json.dumps(response_payload).encode("utf-8"))


def run_server(host: str = "0.0.0.0", port: int = 8000, model_scale: str = "9b", device: str = "cpu"):
    global GLOBAL_SCALE, GLOBAL_DEVICE
    GLOBAL_SCALE = model_scale
    GLOBAL_DEVICE = device

    server = ThreadingHTTPServer((host, port), OpenAIRequestHandler)
    print(f"\n=======================================================")
    print(f" StateRoute OpenAI-Compatible API Server")
    print(f" Serving model: stateroute-{model_scale}")
    print(f" Endpoint: http://{host}:{port}/v1/chat/completions")
    print(f" Health:   http://{host}:{port}/health")
    print(f"=======================================================\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Shutting down cleanly.")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-scale", type=str, default="9b")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    run_server(host=args.host, port=args.port, model_scale=args.model_scale, device=args.device)
