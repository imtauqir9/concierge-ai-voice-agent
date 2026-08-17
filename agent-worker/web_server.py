"""
web_server.py  -  production front door. Static caller UI + /token, one origin.

token_server.py stays the local-dev server (port 5180). This is what runs on
Fly: same routes, same handler, but a production port and a loud warning when
LiveKit credentials are missing. Tokens are minted from the SAME origin that
serves the page, so the browser makes a relative /token request with no CORS and
no mixed-content problem  -  the page is https:// and LiveKit is reached over
wss://.

Environment:
    PORT                 listen port (Fly internal_port; default 8080)
    LIVEKIT_URL          wss://<project>.livekit.cloud
    LIVEKIT_API_KEY      from the LiveKit Cloud dashboard
    LIVEKIT_API_SECRET   set with `fly secrets set`, never committed
    LIVEKIT_ROOM         room name to place callers in

Run:
    python web_server.py
"""

from __future__ import annotations

import os
import sys
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "pipeline"))

from env_loader import load_script_env  # noqa: E402
from livekit_config import room, websocket_url  # noqa: E402
from token_server import Handler  # noqa: E402

PORT = int(os.getenv("PORT", "8080"))


def main() -> None:
    # In the container, configuration arrives as real environment variables;
    # the .env files only fill gaps when one happens to be present.
    load_script_env(ROOT)

    missing = [name for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
               if not os.getenv(name)]
    if missing:
        # Dev defaults are fine locally and dangerous in production, so say so
        # loudly rather than minting tokens signed with "secret".
        print(f"WARNING: falling back to local dev defaults for: {', '.join(missing)}")

    print(f"Concierge AI caller UI on :{PORT}  ->  {websocket_url()} room={room()}")
    ThreadingHTTPServer(("0.0.0.0", PORT), partial(Handler)).serve_forever()


if __name__ == "__main__":
    main()
