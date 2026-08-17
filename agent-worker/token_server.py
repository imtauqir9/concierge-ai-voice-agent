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

import json
import os
import sys
import warnings
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import jwt
from livekit import api

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent

# env_loader is vendored here rather than imported from ../livekit: the deployed
# image ships agent-worker/ and pipeline/ only, and a cross-folder import that
# works locally but not in the container is a deploy-time failure, not a
# build-time one.
from env_loader import load_env_files  # noqa: E402

LOCAL_DEFAULTS = {
    "LIVEKIT_API_KEY": "devkey",
    "LIVEKIT_API_SECRET": "secret",
    "LIVEKIT_ROOM": "concierge-demo-room",
    "LIVEKIT_URL": "http://localhost:7880",
}
PORT = int(os.getenv("CALLER_UI_PORT", "5180"))


def _setting(name: str) -> str:
    return os.getenv(name) or LOCAL_DEFAULTS[name]


def resolved_under(root: Path, url_path: str) -> Path | None:
    """Resolve a URL path inside `root`, or None when it escapes.

    SimpleHTTPRequestHandler.translate_path() drops ".." segments; any override
    has to do the same, or the URL path becomes a filesystem path and every file
    the process can read - starting with pipeline/.env - is downloadable.
    """
    root = root.resolve()
    clean = unquote(urlparse(url_path).path)
    candidate = (root / clean.lstrip("/")).resolve()
    if candidate != root and root not in candidate.parents:
        return None
    return candidate


def _ws_url() -> str:
    """The browser SDK needs a ws:// origin; .env carries the http:// form."""
    url = _setting("LIVEKIT_URL")
    if url.startswith("https://"):
        return "wss://" + url[len("https://"):]
    if url.startswith("http://"):
        return "ws://" + url[len("http://"):]
    return url


def _caller_token() -> str:
    """A caller grant only. The agent joins on its own worker credentials."""
    if _setting("LIVEKIT_API_SECRET") == LOCAL_DEFAULTS["LIVEKIT_API_SECRET"]:
        warnings.filterwarnings("ignore", category=jwt.InsecureKeyLengthWarning)
    return (
        api.AccessToken(_setting("LIVEKIT_API_KEY"), _setting("LIVEKIT_API_SECRET"))
        .with_identity("caller-demo")
        .with_name("Caller Demo")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=_setting("LIVEKIT_ROOM"),
                can_publish=True,      # microphone
                can_subscribe=True,    # the agent's TTS track
            )
        )
        .to_jwt()
    )


class Handler(SimpleHTTPRequestHandler):
    """Static files + one /token endpoint. No agent code here by design."""

    served_root = ROOT

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/token":
            payload = {
                "token": _caller_token(),
                "url": _ws_url(),
                "room": _setting("LIVEKIT_ROOM"),
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/", "/index.html"):
            self.path = "/web/index.html"
        return super().do_GET()

    def translate_path(self, path: str) -> str:
        """Everything is served from served_root, including the vendored client,
        so dev and the deployed image resolve identically."""
        resolved = resolved_under(self.served_root, path)
        return str(resolved) if resolved else str(self.served_root / "__forbidden__")

    def send_head(self):
        if resolved_under(self.served_root, self.path) is None:
            self.send_error(404, "File not found")
            return None
        return super().send_head()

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
    load_env_files((REPO_ROOT / "pipeline" / ".env", ROOT / ".env"))
    if not (ROOT / "web" / "vendor" / "livekit-client.esm.mjs").exists():
        print("Vendored client missing. Copy it once:\n"
              "  cp ../livekit/node_modules/livekit-client/dist/livekit-client.esm.mjs "
              "web/vendor/")
        raise SystemExit(1)
    print(f"Caller UI      http://localhost:{PORT}")
    print(f"LiveKit        {_ws_url()}  room={_setting('LIVEKIT_ROOM')}")
    print("This server runs no agent  -  start agent_worker.py dev separately.")
    ThreadingHTTPServer(("0.0.0.0", PORT), partial(Handler)).serve_forever()


if __name__ == "__main__":
    main()
