"""JSON responses for the stdlib HTTP handlers used by the demo servers.

livekit/talk_server.py and agent-worker/token_server.py both serve static files
plus a couple of JSON endpoints, and both spelled out the same encode ->
send_response -> two headers -> write sequence. A handler that forgets
Content-Length leaves the browser waiting on the connection, so the sequence is
worth having exactly once.
"""

from __future__ import annotations

import json


class JSONResponseMixin:
    """Add `send_json` to a BaseHTTPRequestHandler subclass."""

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
