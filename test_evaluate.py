from pathlib import Path
import tempfile
import unittest

from evaluate import measurements, ndcg_at_k, verify

class EvaluationTests(unittest.TestCase):
    def test_perfect(self):
        result = measurements(["large", "small", "none"], {"large": 3, "small": 1, "none": 0})
        self.assertEqual(result["ndcg@10"], 1.0)
        self.assertEqual(result["known_recall@10"], 1.0)

    def test_missing_and_unjudged(self):
        r = measurements(["unlabeled", "small"], {"large": 3, "small": 1})
        self.assertEqual(r["known_recall@10"], 0.5)
        self.assertEqual(r["top1_known_relevant"], 0)
        self.assertEqual(r["judged_positions@10"], 0.1)
        self.assertLess(r["ndcg@10"], 1)

    def test_preassigned_gains_are_not_exponentiated(self):
        labels = {"high": 3, "low": 1}
        self.assertAlmostEqual(ndcg_at_k(["low", "high"], labels, 2), 0.7967075809905066)
        self.assertAlmostEqual(ndcg_at_k(["low", "high"], labels, 1), 1 / 3)

    def test_duplicate_ranks_rejected_even_beyond_cutoff(self):
        labels = {"high": 3, "low": 1}
        for order in (["high"] * 10, ["high", "low", "high"]):
            with self.subTest(order=order):
                with self.assertRaisesRegex(ValueError, "duplicate document"):
                    measurements(order, labels, k=2)
                with self.assertRaisesRegex(ValueError, "duplicate document"):
                    ndcg_at_k(order, labels, 2)

    def test_metric_names_reflect_requested_cutoff(self):
        result = measurements(["large", "small", "unknown"], {"large": 3, "small": 1}, k=2)
        self.assertEqual(result["ndcg@2"], 1.0)
        self.assertEqual(result["known_recall@2"], 1.0)
        self.assertEqual(result["judged_positions@2"], 1.0)
        self.assertNotIn("ndcg@10", result)

    def test_invalid_cutoffs_and_gains_rejected(self):
        for k in (0, -1, True, 1.5):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "cutoff"):
                measurements(["a"], {"a": 3}, k=k)
        for gain in (2, -1, True, 3.0):
            with self.subTest(gain=gain), self.assertRaisesRegex(ValueError, "judgment gains"):
                measurements(["a"], {"a": gain})

    def test_no_positive_raises(self):
        with self.assertRaisesRegex(ValueError, "no known relevant"):
            measurements(["a"], {"a": 0})

    def test_checksum_guard(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "eng.tsv").write_text("modified")
            with self.assertRaisesRegex(ValueError, "pinned checksum"):
                verify(path)

if __name__ == "__main__":
    unittest.main()
