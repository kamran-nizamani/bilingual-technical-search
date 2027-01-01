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

    def test_cli_rejects_duplicate_json_fields_in_corpus(self):
        # A later key must not silently overwrite an earlier source/translation.
        conflicts = (
            '{"id":"first","id":"second","title":"t","text":"term"}',
            '{"id":"x","title":"t","text":"first","text":"term"}',
            '{"id":"x","title":"t","text":"v","english":"first","english":"term"}',
        )
        for raw in conflicts:
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as d:
                loc = Path(d) / "x.jsonl"
                loc.write_text(raw + "\n", encoding="utf-8")
                run = subprocess.run(
                    [sys.executable, str(HERE / "techsearch.py"), str(loc), "term"],
                    capture_output=True, text=True, encoding="utf-8", timeout=5)
                self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
                self.assertEqual(run.stdout, "")
                self.assertIn("duplicate JSON field", run.stderr)
                self.assertIn("x.jsonl:1", run.stderr)

    def test_invalid_utf8_has_exact_corpus_line_and_no_partial_cli_report(self):
        for separator in (b"\n", b"\r\n", b"\r"):
            with self.subTest(separator=separator), tempfile.TemporaryDirectory() as d:
                loc = Path(d) / "broken.jsonl"
                first = json.dumps({"id": "first", "title": "数据库", "text": "term"},
                                   ensure_ascii=False).encode("utf-8")
                bad = b'{"id":"second","title":"second","text":"bad\xff"}'
                loc.write_bytes(first + separator + bad + separator)
                records = documents(loc)
                try:
                    self.assertEqual(next(records).id, "first")
                    with self.assertRaisesRegex(ValueError, r"broken\.jsonl:2: invalid UTF-8"):
                        next(records)
                finally:
                    records.close()
                run = subprocess.run(
                    [sys.executable, str(HERE / "techsearch.py"), str(loc), "term"],
                    capture_output=True, text=True, encoding="utf-8", timeout=5)
                self.assertEqual(run.returncode, 2)
                self.assertEqual(run.stdout, "")
                self.assertIn("broken.jsonl:2: invalid UTF-8", run.stderr)

    def test_valid_utf8_and_newline_styles_are_preserved(self):
        rows = [
            {"id": "中文", "title": "数据库", "text": "indexed term", "english": ""},
            {"id": "emoji", "title": "🙂", "text": "term", "english": "term"},
        ]
        for separator in (b"\n", b"\r\n", b"\r"):
            with self.subTest(separator=separator), tempfile.TemporaryDirectory() as d:
                loc = Path(d) / "valid.jsonl"
                loc.write_bytes(separator.join(
                    json.dumps(row, ensure_ascii=False).encode("utf-8") for row in rows) + separator)
                self.assertEqual(list(documents(loc)), [Document(**row) for row in rows])

    def test_engine_rejects_duplicate_document_ids_in_direct_api(self):
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            Engine(Document("same", title, "term") for title in ("first", "second"))
        engine = Engine([Document("a", "first", "term"), Document("b", "second", "term")])
        self.assertEqual({d["id"] for d in engine.search("term")}, {"a", "b"})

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
