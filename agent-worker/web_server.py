"""
web_server.py  -  production front door. Static caller UI + /token, one origin.

token_server.py stays the local-dev server (port 5180, serves node_modules from
../livekit). This is what runs on Fly: it serves a self-contained web/ directory
and mints tokens from the SAME origin, so the browser makes a relative /token
request with no CORS and no mixed-content problem  -  the page is https:// and
LiveKit is reached over wss://.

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
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import token_server

ROOT = Path(__file__).resolve().parent
PORT = int(os.getenv("PORT", "8080"))


class Handler(token_server.Handler):
    """token_server's routes, but serving the vendored web/ directory only.

    The dev handler maps /node_modules/ to ../livekit, which does not exist in
    the image  -  the LiveKit client is vendored into web/vendor/ instead.
    """

    served_root = ROOT


def main() -> None:
    # In the container, configuration arrives as real environment variables;
    # load_env_files only fills gaps when a .env happens to be present.
    token_server.load_env_files((ROOT.parent / "pipeline" / ".env", ROOT / ".env"))

    missing = [name for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
               if not os.getenv(name)]
    if missing:
        # This is the public front door: falling back to "devkey"/"secret" here
        # means anyone who knows the published dev credentials can mint their own
        # tokens for the deployment. Refuse to boot instead of warning.
        raise SystemExit(
            "Refusing to start: no configuration for "
            f"{', '.join(missing)}. Set them with `fly secrets set` (or export them "
            "locally); token_server.py is the dev server with local defaults."
        )

    print(f"Concierge AI caller UI on :{PORT}  ->  {token_server._ws_url()} "
          f"room={token_server._setting('LIVEKIT_ROOM')}")
    ThreadingHTTPServer(("0.0.0.0", PORT), partial(Handler)).serve_forever()


if __name__ == "__main__":
    main()
