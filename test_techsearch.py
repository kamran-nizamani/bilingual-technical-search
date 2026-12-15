import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from techsearch import BM25, Document, Engine, documents, tokens

HERE = Path(__file__).parent

class SearchTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(documents(HERE / "demo.jsonl"))

    def test_normalized_terms(self):
        self.assertEqual(list(tokens("ＧＰＵ PostgreSQL, 数据库!")), ["gpu", "postgresql", "数据", "据库"])

    def test_chinese_no_spaces(self):
        result = self.engine.search("数据库索引", "native")
        self.assertEqual(result[0]["id"], "index")
        self.assertIn("索引", result[0]["evidence"]["native"]["matches"])

    def test_translation_transfers_english_query(self):
        self.assertEqual(self.engine.search("duplicate delivery", "native"), [])
        result = self.engine.search("duplicate delivery", "translation")
        self.assertEqual(result[0]["id"], "queue")
        self.assertIn("delivery", result[0]["evidence"]["translation"]["matches"])

    def test_fusion_evidence(self):
        result = self.engine.search("GPU 张量 memory", "hybrid")
        self.assertEqual(result[0]["id"], "gpu")
        self.assertEqual(set(result[0]["evidence"]), {"native", "translation"})
        self.assertAlmostEqual(result[0]["score"], 2/61)

    def test_no_overlap(self):
        self.assertEqual(self.engine.search("volcanic ash sedimentation"), [])

    def test_stable_tie_and_limit(self):
        docs = [Document("b", "term", "same"), Document("a", "term", "same")]
        self.assertEqual(BM25(docs, "native").rank("term", 1)[0][0], "a")

    def test_read_rejects_duplicate_and_bad_types(self):
        with tempfile.TemporaryDirectory() as d:
            loc = Path(d) / "x.jsonl"
            loc.write_text('{"id":"x","title":"t","text":"v"}\n' * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                list(documents(loc))
            loc.write_text('{"id":true,"title":"t","text":"v"}\n')
            with self.assertRaisesRegex(ValueError, "nonblank"):
                list(documents(loc))

    def test_cli_invalid_rows_are_rejected_before_indexing(self):
        good = '{"id":"ok","title":"lattice","text":"valid \\ud83d\\ude03"}'
        cases = (
            ('{"id":"bad","title":"first","title":"lattice","text":"routing"}',
             "duplicate field name"),
            ('{"id":"bad","title":"lattice","text":"invalid \\ud800"}',
             "invalid Unicode"),
        )
        with tempfile.TemporaryDirectory() as d:
            loc = Path(d) / "corpus.jsonl"
            for row, message in cases:
                with self.subTest(message=message):
                    loc.write_text(good + "\n" + row + "\n", encoding="utf-8")
                    result = subprocess.run(
                        [sys.executable, str(HERE / "techsearch.py"), str(loc), "lattice"],
                        capture_output=True, text=True, encoding="utf-8",
                    )
                    self.assertEqual((result.returncode, result.stdout), (2, ""))
                    self.assertIn("corpus.jsonl:2:", result.stderr)
                    self.assertIn(message, result.stderr)
            loc.write_text(good + "\n", encoding="utf-8")
            self.assertEqual(len(list(documents(loc))), 1)

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(HERE / "techsearch.py"), str(HERE / "demo.jsonl"), *args],
                              capture_output=True, text=True, encoding="utf-8")

    def test_cli_positive_and_abstention(self):
        found = self.run_cli("request tracing", "-k", "1")
        self.assertEqual(found.returncode, 0, found.stderr)
        self.assertEqual(json.loads(found.stdout)["results"][0]["id"], "trace")
        miss = self.run_cli("volcanic ash")
        self.assertEqual(miss.returncode, 0, miss.stderr)
        self.assertEqual(json.loads(miss.stdout)["status"], "no_lexical_match")

    def test_cli_invalid_limit_exits_nonzero(self):
        bad = self.run_cli("request tracing", "-k", "0")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("result count", bad.stderr)

if __name__ == "__main__":
    unittest.main()
