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

    def test_symbol_names_survive_punctuation_joined_prefixes(self):
        cases = {
            "modern-C++": ["modern", "c++"],
            "GPU-C++17": ["gpu", "c++17", "c++"],
            "interop.C#": ["interop", "c#"],
            "python+F#": ["python", "f#"],
            "GPU-Ｃ＋＋１７": ["gpu", "c++17", "c++"],
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(list(tokens(query, "technical")), expected)
        # Keep ordinary compounds and identifiers, and do not match language
        # prefixes embedded inside longer alphanumeric names.
        for query in ("foo_c++", "non-C++ish", "python+foo", "gpu-v1.2"):
            self.assertEqual(list(tokens(query, "technical")), list(tokens(query)))

    def test_punctuation_joined_document_and_query_keep_language_evidence(self):
        docs = [
            Document("cpp", "Modern-C++", "guide", "GPU-C++17 guide"),
            Document("c", "Modern-C", "guide", "GPU-C guide"),
            Document("cs", "Interop.C#", "guide", "interop.C# guide"),
            Document("fs", "Python+F#", "guide", "python+F# guide"),
        ]
        engine = Engine(docs, tokenizer="technical")
        for mode in ("native", "translation", "hybrid"):
            with self.subTest(mode=mode):
                for query, expected, match in (("C++", "cpp", "c++"), ("C#", "cs", "c#"), ("F#", "fs", "f#")):
                    results = engine.search(query, mode)
                    self.assertEqual([r["id"] for r in results], [expected])
                    for info in results[0]["evidence"].values():
                        self.assertIn(match, info["matches"])
        # The matching evidence is retained for a compound query as well.
        result = engine.search("modern-C++", "native")
        self.assertEqual(result[0]["id"], "cpp")
        self.assertIn("c++", result[0]["evidence"]["native"]["matches"])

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

    def test_technical_han_ranges_keep_assigned_ideographs_and_exclude_gaps(self):
        # Unicode 17 Unified_Ideograph includes supplementary extensions G–J
        # and selected compatibility ideographs that NFKC leaves unchanged.
        for term in ("\U00030000\U00030001", "\U00031350\U00031351", "\U000323b0\U000323b1",
                     "\ufa0e\ufa0f", "\U00033479"):
            with self.subTest(term=term):
                self.assertEqual(list(tokens(term, "technical")), [term])
                self.assertEqual(list(tokens(term, "legacy")), [])
        mixed = "数\U00030000据"
        with self.subTest(term=mixed):
            self.assertEqual(list(tokens(mixed, "technical")), ["数\U00030000", "\U00030000据"])
        # An unassigned gap must separate runs, not manufacture search evidence.
        for gap in ("\U0002a6e0", "\U0003134b", "\U0003347a"):
            with self.subTest(gap=gap):
                self.assertEqual(list(tokens(gap, "technical")), [])
        self.assertEqual(list(tokens("数\U0003134b据", "technical")), ["数", "据"])
        self.assertEqual(list(tokens("数据库 GPU C++17", "technical")),
                         ["数据", "据库", "gpu", "c++17", "c++"])

    def test_cli_modern_han_evidence_in_both_channels(self):
        phrase = "\U00030000\U00031350"
        fixtures = [
            Document("rare", "资料", phrase, phrase),
            Document("control", "普通资料", "test", "ordinary translation"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.jsonl"
            corpus.write_text("".join(json.dumps(d.__dict__, ensure_ascii=False) + "\n" for d in fixtures),
                              encoding="utf-8")
            for mode in ("native", "translation", "hybrid"):
                for tokenizer in ("legacy", "technical"):
                    with self.subTest(mode=mode, tokenizer=tokenizer):
                        run = subprocess.run([sys.executable, str(HERE / "techsearch.py"), str(corpus),
                                              phrase, "--mode", mode, "--tokenizer", tokenizer],
                                             capture_output=True, text=True, encoding="utf-8", timeout=5)
                        self.assertEqual(run.returncode, 0, run.stderr)
                        result = json.loads(run.stdout)
                        if tokenizer == "legacy":
                            self.assertEqual(result["status"], "no_lexical_match")
                            self.assertEqual(result["results"], [])
                        else:
                            self.assertEqual(result["status"], "ok")
                            self.assertEqual([row["id"] for row in result["results"]], ["rare"])
                            for evidence in result["results"][0]["evidence"].values():
                                self.assertEqual(evidence["matches"], [phrase])
                            if mode == "hybrid":
                                self.assertEqual(set(result["results"][0]["evidence"]), {"native", "translation"})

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
