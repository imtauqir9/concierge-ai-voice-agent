"""
test_token_server.py  -  the caller UI serves files; prove it serves only its own.

token_server.Handler and web_server.Handler both override translate_path, which
is where SimpleHTTPRequestHandler normally strips "..". An override that forgets
to makes the URL path a filesystem path, and the first thing a "../" reaches from
agent-worker/ is pipeline/.env.

    python -m unittest -v test_token_server.py
"""

from __future__ import annotations

import unittest
from pathlib import Path

import token_server
import web_server

ROOT = Path(token_server.ROOT)


class ConfinementTests(unittest.TestCase):
    def test_normal_asset_resolves_inside_the_served_root(self):
        resolved = token_server.resolved_under(ROOT, "/web/vendor/livekit-client.esm.mjs")
        self.assertEqual(resolved, ROOT / "web" / "vendor" / "livekit-client.esm.mjs")

    def test_traversal_is_rejected(self):
        for path in (
            "/../pipeline/.env",
            "/web/../../pipeline/.env",
            "/%2e%2e/pipeline/.env",
            "/../../../../etc/passwd",
        ):
            with self.subTest(path=path):
                self.assertIsNone(token_server.resolved_under(ROOT, path))

    def test_query_string_does_not_smuggle_a_path(self):
        resolved = token_server.resolved_under(ROOT, "/web/index.html?x=../../etc/passwd")
        self.assertEqual(resolved, ROOT / "web" / "index.html")

    def test_both_handlers_confine_to_the_agent_worker_directory(self):
        for handler in (token_server.Handler, web_server.Handler):
            with self.subTest(handler=handler.__name__):
                self.assertEqual(Path(handler.served_root).resolve(), ROOT.resolve())


if __name__ == "__main__":
    unittest.main()
