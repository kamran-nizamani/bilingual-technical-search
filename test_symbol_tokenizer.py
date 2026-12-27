"""Regression controls for symbol-bearing programming-language names."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from techsearch import Document, Engine, tokens

HERE = Path(__file__).parent
FIXTURES = [
    Document("c", "C language", "manual", "C programming"),
    Document("cpp", "C++ language", "manual", "C++ programming"),
    Document("csharp", "C# language", "manual", "C# programming"),
    Document("f", "F language", "manual", "F programming"),
    Document("fsharp", "F# language", "manual", "F# programming"),
    Document("version", "C++17 language", "manual", "C++17 programming"),
]

class SymbolTokenizerTests(unittest.TestCase):
    def test_preserves_fullwidth_and_version_bearing_language_terms(self):
        self.assertEqual(list(tokens("Ｃ＋＋ C# F# C++17", tokenizer="technical")),
                         ["c++", "c#", "f#", "c++17", "c++"])
        self.assertEqual(list(tokens("PostgreSQL v1.2 数据库", tokenizer="technical")),
                         list(tokens("PostgreSQL v1.2 数据库")))
        self.assertEqual(list(tokens("abc# C++ish", tokenizer="technical")), ["abc", "c", "ish"])

    def test_symbol_names_do_not_collapse_in_either_index(self):
        engine = Engine(FIXTURES, tokenizer="technical")
        for mode in ("native", "translation", "hybrid"):
            for query, expected in [("C", {"c"}), ("C++", {"cpp", "version"}),
                                    ("C#", {"csharp"}), ("F#", {"fsharp"})]:
                with self.subTest(query=query, mode=mode):
                    results = engine.search(query, mode)
                    self.assertEqual({r["id"] for r in results}, expected)
                    for result in results:
                        for info in result["evidence"].values():
                            self.assertIn(query.lower(), info["matches"])

    def test_version_reinforces_exact_name_without_bare_numeric_token(self):
        engine = Engine(FIXTURES + [Document("number", "Version 17", "manual")], tokenizer="technical")
        result = engine.search("C++17", "native")
        self.assertEqual(result[0]["id"], "version")
        self.assertEqual(set(result[0]["evidence"]["native"]["matches"]), {"c++", "c++17"})
        self.assertEqual({r["id"] for r in result}, {"version", "cpp"})

    def test_legacy_default_preserves_existing_index_contract(self):
        engine = Engine(FIXTURES)
        self.assertEqual(list(tokens("C++ C# F#")), ["c", "c", "f"])
        self.assertEqual(engine.search("C++", "native"), Engine(FIXTURES, tokenizer="legacy").search("C++", "native"))
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            Engine(FIXTURES, tokenizer="unknown")

    def test_cli_opt_in_reports_symbol_evidence_and_legacy_stays_default(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.jsonl"
            corpus.write_text("".join(json.dumps(d.__dict__) + "\n" for d in FIXTURES), encoding="utf-8")
            def run(*args):
                return subprocess.run([sys.executable, str(HERE / "techsearch.py"), str(corpus), "C#", "--mode", "native", *args],
                                      capture_output=True, text=True, encoding="utf-8", timeout=5)
            classic = run()
            self.assertEqual(classic.returncode, 0, classic.stderr)
            self.assertGreater(len(json.loads(classic.stdout)["results"]), 1)
            technical = run("--tokenizer", "technical")
            self.assertEqual(technical.returncode, 0, technical.stderr)
            data = json.loads(technical.stdout)
            self.assertEqual(data["tokenizer"], "technical")
            self.assertEqual([r["id"] for r in data["results"]], ["csharp"])
            self.assertEqual(data["results"][0]["evidence"]["native"]["matches"], ["c#"])

if __name__ == "__main__":
    unittest.main()
