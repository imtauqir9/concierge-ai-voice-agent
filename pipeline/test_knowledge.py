"""Tests for the policy retriever's fallback and empty-result paths.

`test_features.py` already covers the happy path through FTS5. What is untested
is what happens when FTS5 is missing from the host's SQLite build or the MATCH
query is rejected - the lexical fallback exists precisely so retrieval keeps
working there, and a silent regression in it would leave the agent ungrounded.
"""

from __future__ import annotations

import sqlite3
import unittest
from unittest.mock import MagicMock, patch

from knowledge import KnowledgeBase, _chunks_from_markdown, search_hotel_knowledge
import knowledge


def _base_without_fts5() -> KnowledgeBase:
    """A knowledge base built on a SQLite that rejects the FTS5 table."""
    connection = MagicMock()
    connection.execute.side_effect = sqlite3.OperationalError("no such module: fts5")
    with patch("sqlite3.connect", return_value=connection):
        return KnowledgeBase()


class ChunkingTests(unittest.TestCase):
    def test_sections_become_chunks_titled_by_their_heading(self):
        chunks = _chunks_from_markdown(knowledge.KNOWLEDGE_ROOT / "hotel_policies.md")
        sections = [chunk["section"] for chunk in chunks]
        self.assertIn("Cancellation", sections)
        self.assertIn("Pets", sections)
        self.assertTrue(all(chunk["source"] == "hotel_policies.md" for chunk in chunks))
        self.assertTrue(all(chunk["text"] for chunk in chunks))


class FallbackTests(unittest.TestCase):
    def test_a_sqlite_build_without_fts5_still_retrieves(self):
        base = _base_without_fts5()
        self.assertIsNone(base.connection)
        self.assertTrue(base.chunks)  # the Markdown is still parsed
        matches = base.search("What is the cancellation policy?")
        self.assertEqual(matches[0]["section"], "Cancellation")
        self.assertLess(matches[0]["score"], 0)  # negated, so lower still sorts first

    def test_a_rejected_match_query_falls_back_instead_of_raising(self):
        base = KnowledgeBase()
        self.assertIsNotNone(base.connection)
        base.connection = MagicMock()
        base.connection.execute.side_effect = sqlite3.OperationalError("fts5: syntax error")
        self.assertEqual(base.search("cancellation")[0]["section"], "Cancellation")

    def test_the_lexical_fallback_honours_the_result_limit(self):
        base = _base_without_fts5()
        self.assertEqual(len(base.search("hotel policy pets parking breakfast", limit=2)), 2)

    def test_an_empty_fts_result_set_falls_through_to_lexical_scoring(self):
        base = KnowledgeBase()
        base.connection = MagicMock()
        base.connection.execute.return_value.fetchall.return_value = []
        self.assertEqual(base.search("parking")[0]["section"], "Parking")


class EmptyResultTests(unittest.TestCase):
    def test_a_query_of_only_stop_words_matches_nothing(self):
        self.assertEqual(KnowledgeBase().search("what is the policy"), [])

    def test_an_unmatched_query_offers_a_transfer_rather_than_a_guess(self):
        result = search_hotel_knowledge("helipad landing clearance")
        self.assertEqual(result["sources"], [])
        self.assertIn("No grounded hotel policy was found", result["result"])

    def test_a_match_is_returned_with_its_section_label_and_source(self):
        result = search_hotel_knowledge("How much is parking?", limit=1)
        self.assertEqual(result["sources"], ["hotel_policies.md#Parking"])
        self.assertTrue(result["result"].startswith("Grounded hotel knowledge:\n[Parking]"))


if __name__ == "__main__":
    unittest.main()
