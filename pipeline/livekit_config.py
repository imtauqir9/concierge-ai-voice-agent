"""LiveKit connection settings and join tokens, in one place.

Four entry points need the same four values and the same token grant:
livekit/create_token.py, livekit/create_room.py, livekit/talk_server.py, and
agent-worker/token_server.py. They each had their own copy of the defaults, the
http -> ws rewrite, the InsecureKeyLengthWarning filter, and the AccessToken
builder  -  four copies that drifted (one defaulted LIVEKIT_URL to ws://, the
rest to http://, and two disagreed on how a missing key was resolved).

Importing livekit.api is deferred to token minting so a caller that only needs
a room name or a URL stays dependency-light.
"""

from __future__ import annotations

import os
import warnings

LOCAL_DEFAULTS = {
    "LIVEKIT_URL": "http://localhost:7880",
    "LIVEKIT_API_KEY": "devkey",
    "LIVEKIT_API_SECRET": "secret",
    "LIVEKIT_ROOM": "concierge-demo-room",
}


def setting(name: str) -> str:
    """A LIVEKIT_* value, falling back to the local dev default.

    Empty is treated as unset: `LIVEKIT_API_KEY=` in a .env used to mint tokens
    signed with an empty key rather than the dev credentials.
    """
    return os.getenv(name) or LOCAL_DEFAULTS[name]


def room() -> str:
    return setting("LIVEKIT_ROOM")


def websocket_url() -> str:
    """The browser SDK needs a ws:// origin; .env carries the http:// form."""
    url = setting("LIVEKIT_URL")
    if url.startswith("https://"):
        return "wss://" + url[len("https://"):]
    if url.startswith("http://"):
        return "ws://" + url[len("http://"):]
    return url


def using_dev_secret() -> bool:
    """True when the API secret is still the published local dev value."""
    return setting("LIVEKIT_API_SECRET") == LOCAL_DEFAULTS["LIVEKIT_API_SECRET"]


def access_token(identity: str, name: str | None = None, room_name: str | None = None) -> str:
    """Mint a room-join token that can publish a mic and subscribe to audio."""
    import jwt
    from livekit import api

    if using_dev_secret():
        # The dev secret is too short for PyJWT's taste, and the warning is
        # noise on a machine that is deliberately running the dev server.
        warnings.filterwarnings("ignore", category=jwt.InsecureKeyLengthWarning)

    return (
        api.AccessToken(setting("LIVEKIT_API_KEY"), setting("LIVEKIT_API_SECRET"))
        .with_identity(identity)
        .with_name(name or identity)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name or room(),
                can_publish=True,      # microphone
                can_subscribe=True,    # the agent's TTS track
            )
        )
        .to_jwt()
    )
