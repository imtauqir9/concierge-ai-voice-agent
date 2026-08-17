"""Create a LiveKit room join token for a caller or agent participant.

Optional:
    LIVEKIT_API_KEY
    LIVEKIT_API_SECRET
    LIVEKIT_ROOM

Example:
    python create_token.py --identity caller-demo --name "Caller Demo"
    python create_token.py --identity concierge-agent --name "Concierge Agent"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "pipeline"))

from env_loader import load_script_env  # noqa: E402
from livekit_config import access_token, room  # noqa: E402


def main() -> None:
    load_script_env(ROOT)
    parser = argparse.ArgumentParser(description="Create a LiveKit room join token")
    parser.add_argument("--identity", required=True, help="Unique participant identity")
    parser.add_argument("--name", default=None, help="Human-readable participant name")
    parser.add_argument("--room", default=None, help="Room to join (default: $LIVEKIT_ROOM)")
    args = parser.parse_args()

    print(access_token(args.identity, args.name, args.room or room()))


if __name__ == "__main__":
    main()
