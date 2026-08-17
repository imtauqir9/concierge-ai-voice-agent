"""Create a LiveKit room for the optional room/session demo.

Optional:
    LIVEKIT_URL
    LIVEKIT_API_KEY
    LIVEKIT_API_SECRET
    LIVEKIT_ROOM
"""

from __future__ import annotations

import asyncio
import sys
import warnings
from pathlib import Path

import jwt
from livekit import api

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "pipeline"))

from env_loader import load_script_env  # noqa: E402
from livekit_config import room, setting, using_dev_secret  # noqa: E402


async def main() -> None:
    load_script_env(ROOT)
    room_name = room()
    if using_dev_secret():
        warnings.filterwarnings("ignore", category=jwt.InsecureKeyLengthWarning)
    try:
        async with api.LiveKitAPI(
            url=setting("LIVEKIT_URL"),
            api_key=setting("LIVEKIT_API_KEY"),
            api_secret=setting("LIVEKIT_API_SECRET"),
        ) as lkapi:
            created = await lkapi.room.create_room(
                api.CreateRoomRequest(
                    name=room_name,
                    empty_timeout=10 * 60,
                    max_participants=10,
                )
            )
    except Exception as exc:
        print(f"failed to create room {room_name!r}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"created room: {created.name}")


if __name__ == "__main__":
    asyncio.run(main())
