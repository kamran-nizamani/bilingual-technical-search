import json
import os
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

    def test_cli_rejects_unpaired_surrogates_before_search(self):
        # JSON may be UTF-8 on disk but escaped strings can decode to invalid
        # Unicode. Validate every field, even when a query would not return it.
        for field in ("id", "title", "text", "english"):
            for bad in ("\ud800", "\udfff"):
                for query in ("term", "absent"):
                    with self.subTest(field=field, bad=repr(bad), query=query), tempfile.TemporaryDirectory() as d:
                        loc = Path(d) / "x.jsonl"
                        valid = {"id": "good", "title": "title", "text": "term"}
                        invalid = {"id": "bad", "title": "title", "text": "term", "english": "term"}
                        invalid[field] += bad
                        loc.write_text(json.dumps(valid) + "\n" + json.dumps(invalid) + "\n", encoding="utf-8")
                        run = subprocess.run(
                            [sys.executable, str(HERE / "techsearch.py"), str(loc), query],
                            capture_output=True, text=True, encoding="utf-8", timeout=5)
                        self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
                        self.assertEqual(run.stdout, "")
                        self.assertIn("x.jsonl:2", run.stderr)
                        self.assertIn(field, run.stderr)
                        self.assertIn("invalid Unicode", run.stderr)
                        self.assertNotIn("Traceback", run.stderr)

    def test_cli_accepts_supplementary_characters_escaped_or_literal(self):
        row = {"id": "id😀", "title": "𠀀资料😀", "text": "term𠀀",
               "english": "term😀"}
        for escape in (True, False):
            with self.subTest(escape=escape), tempfile.TemporaryDirectory() as d:
                loc = Path(d) / "x.jsonl"
                loc.write_text(json.dumps(row, ensure_ascii=escape) + "\n", encoding="utf-8")
                self.assertEqual(list(documents(loc)), [Document(**row)])
                run = subprocess.run(
                    [sys.executable, str(HERE / "techsearch.py"), str(loc), "𠀀", "--mode", "native"],
                    capture_output=True, text=True, encoding="utf-8", timeout=5)
                self.assertEqual(run.returncode, 0, run.stderr)
                result = json.loads(run.stdout)["results"][0]
                self.assertEqual(result["id"], row["id"])
                self.assertEqual(result["title"], row["title"])
                self.assertIn("𠀀", result["evidence"]["native"]["matches"])

    @unittest.skipUnless(os.name == "posix", "raw byte argv requires POSIX")
    def test_cli_rejects_invalid_utf8_query_bytes_without_printing_invalid_json(self):
        # POSIX decodes malformed argv using surrogateescape. On the old CLI
        # these bytes were echoed unchanged into a successful JSON response.
        for tokenizer in ("legacy", "technical"):
            for query in (b"GPU\xff", b"absent\xff"):
                with self.subTest(tokenizer=tokenizer, query=query):
                    run = subprocess.run(
                        [sys.executable, str(HERE / "techsearch.py"), str(HERE / "demo.jsonl"),
                         query, "--tokenizer", tokenizer],
                        capture_output=True, timeout=5,
                        env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8:surrogateescape"},
                    )
                    self.assertEqual(run.returncode, 2)
                    self.assertEqual(run.stdout, b"")
                    self.assertIn("invalid Unicode in query", run.stderr.decode("utf-8"))

    def test_direct_engine_rejects_invalid_unicode_before_ranking(self):
        for tokenizer in ("legacy", "technical"):
            engine = Engine(documents(HERE / "demo.jsonl"), tokenizer=tokenizer)
            for bad in ("\ud800", "\udfff"):
                with self.subTest(tokenizer=tokenizer, query=repr(bad)):
                    with self.assertRaisesRegex(ValueError, "invalid Unicode in query"):
                        engine.search("GPU" + bad)
                for field in ("id", "title", "text", "english"):
                    with self.subTest(tokenizer=tokenizer, field=field, bad=repr(bad)):
                        row = dict(id="fixture", title="GPU", text="term", english="GPU")
                        row[field] += bad
                        with self.assertRaisesRegex(ValueError, f"invalid Unicode in {field}"):
                            Engine([Document(**row)], tokenizer=tokenizer)

    def test_direct_engine_allows_valid_replacement_and_supplementary_characters(self):
        doc = Document("id😀", "𠀀资料�😀", "GPU 𠀀", "GPU �")
        for tokenizer in ("legacy", "technical"):
            engine = Engine([doc], tokenizer=tokenizer)
            results = engine.search("GPU�😀")
            self.assertEqual(results[0]["id"], doc.id)
            self.assertEqual(results[0]["title"], doc.title)
            json.dumps(results, ensure_ascii=False).encode("utf-8", errors="strict")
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

    def test_deeply_nested_jsonl_rejected_at_its_own_line_without_traceback(self):
        first = b'{"id":"first","title":"valid","text":"term"}'
        # The schema is flat regardless of a runtime's JSON recursion limit.
        # A syntactically valid but deeply nested row must not crash the CLI.
        nested = (
            b"[" * 10_000 + b"0" + b"]" * 10_000,
            b'{"id":"bad","title":"valid","text":' + b'{"x":' * 10_000
            + b"0" + b"}" * 10_000 + b"}",
        )
        for index, bad in enumerate(nested):
            with self.subTest(shape=index), tempfile.TemporaryDirectory() as d:
                loc = Path(d) / "nested.jsonl"
                loc.write_bytes(first + b"\n" + bad + b"\n")
                for tokenizer in ("legacy", "technical"):
                    with self.subTest(tokenizer=tokenizer):
                        result = subprocess.run(
                            [sys.executable, str(HERE / "techsearch.py"), str(loc),
                             "term", "--tokenizer", tokenizer],
                            capture_output=True, text=True, encoding="utf-8", timeout=5)
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertEqual(result.stdout, "")
                        self.assertIn("nested.jsonl:2:", result.stderr)
                        self.assertNotIn("Traceback", result.stderr)
                records = documents(loc)
                try:
                    self.assertEqual(next(records).id, "first")
                    with self.assertRaisesRegex(ValueError, r"nested\.jsonl:2:"):
                        next(records)
                finally:
                    records.close()

    def test_engine_rejects_duplicate_document_ids_in_direct_api(self):
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            Engine(Document("same", title, "term") for title in ("first", "second"))
        engine = Engine([Document("a", "first", "term"), Document("b", "second", "term")])
        self.assertEqual({d["id"] for d in engine.search("term")}, {"a", "b"})

    def test_direct_engine_rejects_empty_corpus_and_blank_required_fields(self):
        for tokenizer in ("legacy", "technical"):
            with self.subTest(tokenizer=tokenizer, case="empty"):
                with self.assertRaisesRegex(ValueError, "corpus is empty"):
                    Engine(iter(()), tokenizer=tokenizer)
            for field in ("id", "title", "text"):
                for blank in ("", " \t"):
                    with self.subTest(tokenizer=tokenizer, field=field, blank=repr(blank)):
                        row = dict(id="fixture", title="term", text="term")
                        row[field] = blank
                        with self.assertRaisesRegex(ValueError, f"{field}.*nonblank"):
                            Engine([Document(**row)], tokenizer=tokenizer)

    def test_direct_search_distinguishes_invalid_input_from_valid_lexical_miss(self):
        for tokenizer in ("legacy", "technical"):
            engine = Engine([Document("fixture", "资料", "GPU")], tokenizer=tokenizer)
            for blank in ("", " \t"):
                with self.subTest(tokenizer=tokenizer, query=repr(blank)):
                    with self.assertRaisesRegex(ValueError, "query must be nonblank"):
                        engine.search(blank)
            for k in (True, False, 1.0, 2.5, "2", None, 0, 101):
                with self.subTest(tokenizer=tokenizer, k=k):
                    with self.assertRaisesRegex(ValueError, "result count"):
                        engine.search("GPU", k=k)
            with self.subTest(tokenizer=tokenizer, mode="translation"):
                with self.assertRaisesRegex(ValueError, "no usable English translations"):
                    engine.search("GPU", "translation")
            self.assertEqual(engine.search("a term not present", "native"), [])
            self.assertEqual(engine.search("GPU", "hybrid", 1)[0]["id"], "fixture")
            # The translation channel exists when there are usable tokens,
            # even when a particular query has no translation match.
            translated = Engine([Document("fixture", "资料", "GPU", "memory")],
                                tokenizer=tokenizer)
            self.assertEqual(translated.search("volcano", "translation"), [])
            self.assertEqual(translated.search("memory", "translation")[0]["id"], "fixture")

    def test_cli_rejects_missing_translation_but_native_hybrid_still_work(self):
        with tempfile.TemporaryDirectory() as d:
            loc = Path(d) / "x.jsonl"
            loc.write_text(json.dumps(dict(id="fixture", title="资料", text="GPU")) + "\n",
                           encoding="utf-8")
            for mode in ("translation", "native", "hybrid"):
                with self.subTest(mode=mode):
                    run = subprocess.run(
                        [sys.executable, str(HERE / "techsearch.py"), str(loc), "GPU", "--mode", mode],
                        capture_output=True, text=True, encoding="utf-8", timeout=5)
                    if mode == "translation":
                        self.assertEqual((run.returncode, run.stdout), (2, ""))
                        self.assertIn("no usable English translations", run.stderr)
                    else:
                        self.assertEqual(run.returncode, 0, run.stderr)
                        self.assertEqual(json.loads(run.stdout)["results"][0]["id"], "fixture")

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

    def test_cli_json_preserves_unicode_on_limited_output_encodings(self):
        # Actual subprocess pipelines may use a non-UTF-8 codec or a
        # lossy errors handler, even when UTF-8 input is valid.
        row = dict(id="id😀", title="数据库😀", text="GPU 数据库",
                   english="GPU database")
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.jsonl"
            corpus.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            for tokenizer in ("legacy", "technical"):
                for query in ("GPU", "数据库", "不存在的😀"):
                    args = [sys.executable, str(HERE / "techsearch.py"), str(corpus),
                            query, "--tokenizer", tokenizer]
                    baseline = subprocess.run(args, capture_output=True, timeout=5,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                    self.assertEqual(baseline.returncode, 0, baseline.stderr)
                    expected = json.loads(baseline.stdout.decode("utf-8"))
                    self.assertIn(query, baseline.stdout.decode("utf-8"))
                    for output in ("ascii", "cp1252", "ascii:replace",
                                   "cp1252:ignore", "ascii:backslashreplace"):
                        with self.subTest(tokenizer=tokenizer, query=query, output=output):
                            result = subprocess.run(args, capture_output=True, timeout=5,
                                env={**os.environ, "PYTHONIOENCODING": output})
                            self.assertEqual(result.returncode, 0, result.stderr)
                            self.assertEqual(result.stderr, b"")
                            self.assertEqual(json.loads(result.stdout.decode(output.split(":")[0])),
                                             expected)

    def test_cli_invalid_limit_exits_nonzero(self):
        bad = self.run_cli("request tracing", "-k", "0")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("result count", bad.stderr)

if __name__ == "__main__":
    unittest.main()
