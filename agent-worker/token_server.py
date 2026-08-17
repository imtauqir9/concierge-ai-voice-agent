"""
token_server.py  -  serves the caller-only frontend for the room-native worker.

Deliberately thin. Unlike ../livekit/talk_server.py, this server runs NO agent
pipeline: it mints a caller token, serves the page, and gets out of the way.
All conversation happens between the browser and agent_worker.py over LiveKit
room tracks  -  which is the whole point of the room-native architecture.

That is also why the existing ../livekit/web app cannot drive the worker: it
joins as both Caller and Concierge AI and answers over HTTP, so a running worker would
be a second agent on the same call.

Run (with the LiveKit server and agent_worker.py dev both running):
    python token_server.py
    open http://localhost:5180
"""

from __future__ import annotations

import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent

# The env loader, the JSON helper, and the LiveKit settings live in pipeline/,
# which the deployed image ships next to agent-worker/  -  so this import
# resolves identically in dev and in the container.
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from env_loader import load_script_env  # noqa: E402
from json_http import JSONResponseMixin  # noqa: E402
from livekit_config import access_token, room, websocket_url  # noqa: E402

PORT = int(os.getenv("CALLER_UI_PORT", "5180"))


def _caller_token() -> str:
    """A caller grant only. The agent joins on its own worker credentials."""
    return access_token("caller-demo", "Caller Demo")


class Handler(JSONResponseMixin, SimpleHTTPRequestHandler):
    """Static files + one /token endpoint. No agent code here by design."""

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/token":
            return self.send_json({
                "token": _caller_token(),
                "url": websocket_url(),
                "room": room(),
            })
        if path in ("/", "/index.html"):
            self.path = "/web/index.html"
        return super().do_GET()

    def translate_path(self, path: str) -> str:
        """Everything is served from this folder, including the vendored client,
        so dev and the deployed image resolve identically."""
        return str(ROOT / urlparse(path).path.lstrip("/"))

    def log_message(self, fmt: str, *args) -> None:
        """Quiet the per-asset request log, keeping /token and any error.

        args[0] is only a request line for normal logging; send_error() passes an
        HTTPStatus, and testing `"/token" in <HTTPStatus>` raised TypeError on
        every 404, filling the log with tracebacks for a missing favicon.
        """
        first = args[0] if args else ""
        if not isinstance(first, str) or "/token" in first:
            super().log_message(fmt, *args)


def main() -> None:
    load_script_env(ROOT)
    if not (ROOT / "web" / "vendor" / "livekit-client.esm.mjs").exists():
        print("Vendored client missing. Copy it once:\n"
              "  cp ../livekit/node_modules/livekit-client/dist/livekit-client.esm.mjs "
              "web/vendor/")
        raise SystemExit(1)
    print(f"Caller UI      http://localhost:{PORT}")
    print(f"LiveKit        {websocket_url()}  room={room()}")
    print("This server runs no agent  -  start agent_worker.py dev separately.")
    ThreadingHTTPServer(("0.0.0.0", PORT), partial(Handler)).serve_forever()


if __name__ == "__main__":
    main()
