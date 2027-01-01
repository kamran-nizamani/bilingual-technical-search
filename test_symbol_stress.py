"""Verify the fixed symbol stress protocol and score its actual CLI rows."""
import unittest

from symbol_stress import design, run, score_row, summarize


class SymbolStressTests(unittest.TestCase):
    def test_fixture_balancing_and_rotation(self):
        docs, queries, controls, labels = design()
        self.assertEqual(len(docs), 15)
        self.assertEqual(len(labels), 15)
        self.assertEqual(len(queries), 30)
        self.assertEqual(len(controls), 6)
        self.assertEqual(len({(r["topic"], r["symbol"], r["form"]) for r in queries}), 30)
        for row in queries:
            self.assertEqual(labels[row["target"]], {"topic": row["topic"], "symbol": row["symbol"]})
        for symbol in ("C", "C++", "C#", "F", "F#"):
            self.assertEqual(len({row["id"].split("-")[1] for row in docs if labels[row["id"]]["symbol"] == symbol}), 3)

    def test_scoring_wrong_topic_distinct_from_wrong_language(self):
        labels = {"a": {"topic": 0, "symbol": "C#"},
                  "b": {"topic": 1, "symbol": "C#"},
                  "c": {"topic": 0, "symbol": "C++"}}
        first = {"target": "a", "symbol": "C#", "ranked_ids": ["b", "a", "c"], "target_matches": ["c#"]}
        second = {"target": "a", "symbol": "C#", "ranked_ids": ["c"], "target_matches": []}
        self.assertEqual(score_row(first, labels), {
            "target_top1": 0, "wrong_language_top1": 0, "wrong_language_slots": 1,
            "returned_slots": 3, "reciprocal_rank": 0.5, "exact_symbol_target_evidence": 1,
        })
        self.assertEqual(summarize([first, second], labels), {
            "queries": 2, "target_top1": 0, "wrong_language_top1": 1, "wrong_language_slots": 2,
            "returned_slots": 4, "exact_symbol_target_evidence": 1, "mrr_at_3": 0.25, "possible_slots": 6,
        })

    def test_actual_cli_rankings_and_complete_control_report(self):
        report = run()
        _, _, _, labels = design()
        self.assertEqual(len(report["rows"]), 180)
        self.assertEqual(len(report["control_rows"]), 36)
        self.assertEqual(len(report["summary"]), 6)
        counts = {}
        for group in report["summary"]:
            key = (group["mode"], group["profile"])
            self.assertNotIn(key, counts)
            rows = [r for r in report["rows"] if (r["mode"], r["profile"]) == key]
            self.assertEqual(len(rows), 30)
            self.assertEqual(len({(r["target"], r["form"]) for r in rows}), 30)
            for row in rows:
                self.assertEqual(len(row["ranked_ids"]), 3)
                self.assertEqual(len(set(row["ranked_ids"])), 3)
                self.assertTrue(set(row["ranked_ids"]) <= labels.keys())
            independent_wrong = sum(labels[i]["symbol"] != row["symbol"]
                                    for row in rows for i in row["ranked_ids"])
            self.assertEqual(group["wrong_language_slots"], independent_wrong)
            self.assertEqual(group["target_top1"], sum(row["ranked_ids"][0] == row["target"] for row in rows))
            counts[key] = (group["target_top1"], group["wrong_language_top1"], group["wrong_language_slots"],
                           group["exact_symbol_target_evidence"], group["mrr_at_3"])
        # Fixed-template diagnostic snapshot; not a general retrieval requirement.
        self.assertEqual(counts, {
            ("hybrid", "legacy"): (11, 18, 57, 12, 0.6),
            ("hybrid", "technical"): (30, 0, 30, 30, 1.0),
            ("native", "legacy"): (12, 18, 60, 12, 0.666667),
            ("native", "technical"): (30, 0, 60, 30, 1.0),
            ("translation", "legacy"): (8, 18, 57, 8, 0.455556),
            ("translation", "technical"): (20, 0, 30, 30, 0.805556),
        })
        self.assertEqual(report["control_equivalence"],
                         [{"mode": m, "same_ranking": 6, "controls": 6}
                          for m in ("hybrid", "native", "translation")])


if __name__ == "__main__":
    unittest.main()
