"""Local web server for the operator interface (standard library only)."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any

from tomato_grading.hmi.session import Session

MAX_BODY = 1000


def create_server(session: Session, port: int) -> ThreadingHTTPServer:
    """Return a server on the local machine; it is not reachable from the network."""
    page = files("tomato_grading.hmi").joinpath("index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(value).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._json(session.state())
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            # A JSON content type cannot be sent by a form on another website.
            if self.headers.get_content_type() != "application/json":
                self._json({"error": "expected JSON"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 <= length <= MAX_BODY:
                    raise ValueError("request too large")
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/advance":
                    self._json(session.advance(int(body["counts"])))
                elif self.path == "/api/reset":
                    self._json(session.reset_counters())
                elif self.path == "/api/accepted":
                    self._json(session.set_accepted([int(g) for g in body["grades"]]))
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (KeyError, TypeError, ValueError) as error:
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

        def log_message(self, format: str, *args: Any) -> None:
            """Do not print a line for every request."""

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
