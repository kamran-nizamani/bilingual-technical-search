import subprocess
import sys
import unittest
from pathlib import Path

from search import SearchIndex


class PracticeTests(unittest.TestCase):
    def test_index_maps_terms_to_one_based_note_numbers(self):
        index = SearchIndex()
        self.assertEqual([i + 1 for i in index.postings["csv"]], [1, 3])

    def test_two_matches_rank_first(self):
        first, *_ = SearchIndex().search("Python CSV")
        self.assertEqual(first[0], 1)
        self.assertEqual(set(first[3]), {"python", "csv"})
        self.assertAlmostEqual(first[2], sum(first[3].values()))

    def test_rare_term_scores_more_at_same_length_and_frequency(self):
        index = SearchIndex(["common rare", "common words", "other words"])
        parts = index.search("common rare")[0][3]
        self.assertGreater(parts["rare"], parts["common"])

    def test_repeated_query_word_does_not_double_score(self):
        index = SearchIndex()
        self.assertEqual(index.search("csv CSV"), index.search("csv"))

    def test_unknown_and_empty_queries_return_nothing(self):
        index = SearchIndex()
        for query in ("weather", "", "!!!"):
            self.assertEqual(index.search(query), [])

    def test_actual_cli_explains_the_match(self):
        p = subprocess.run([sys.executable, str(Path(__file__).with_name("search.py")), "Python CSV"],
                           capture_output=True, text=True, check=True, timeout=5)
        self.assertIn("1. Note 1:", p.stdout)
        self.assertIn("Index: csv -> 1, 3", p.stdout)
