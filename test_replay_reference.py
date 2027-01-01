"""Negative controls for the pinned-run reference replay protocol."""
from pathlib import Path
import subprocess
import sys
import tempfile
import os
import unittest
from unittest.mock import patch

import replay_reference


class ReferenceReplayTests(unittest.TestCase):
    def replay_fixture(self, topic_one="1.0000", topic_two="0.0000", overall="0.5000"):
        # A small deterministic analogue of the pinned files. Skip only file
        # loading/checksum validation here: execute the actual replay comparison
        # and oracle-output parsing without running an external executable.
        labels = {"1": {"hit": 3}, "2": {"hit": 3, "miss": 0}}
        rankings = {"1": ["hit"], "2": ["miss"]}
        output = (f"ndcg_cut_20 1 {topic_one}\n"
                  f"ndcg_cut_20 2 {topic_two}\n"
                  f"ndcg_cut_20 all {overall}\n")
        completed = subprocess.CompletedProcess([], 0, stdout=output, stderr="")
        with (patch.object(replay_reference, "RUNS", {"fixture.trec": ("fixture", "0.500")}),
              patch.object(replay_reference, "require_digest"),
              patch.object(replay_reference, "load_labels", return_value=labels),
              patch.object(replay_reference, "load_rankings", return_value=rankings),
              patch.object(replay_reference.subprocess, "run", return_value=completed)):
            return replay_reference.replay(Path("fixture"), Path("fixture-oracle"))

    def test_finite_valid_oracle_result(self):
        result = self.replay_fixture()["metrics"]["fixture.trec"]
        self.assertEqual(result["trec_eval_ndcg_at_20"], 0.5)
        self.assertEqual(result["project_ndcg_at_20"], 0.5)
        self.assertEqual(result["max_topic_abs_error_vs_rounded_trec_eval"], 0.0)

    def test_nonfinite_or_out_of_bounds_oracle_results_are_rejected(self):
        cases = [
            {"topic_one": "nan"},
            {"topic_one": "not-a-number"},
            {"topic_two": "NaN"},
            {"overall": "nan"},
            {"topic_one": "inf"},
            {"overall": "-inf"},
            {"topic_one": "1.00001"},
            {"topic_two": "-0.00001"},
        ]
        for kwargs in cases:
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, "invalid reference score"):
                self.replay_fixture(**kwargs)

    def test_finite_incorrect_oracle_still_fails_comparison(self):
        with self.assertRaisesRegex(ValueError, "differs beyond oracle"):
            self.replay_fixture(topic_one="0.9000")

    @unittest.skipUnless(os.name == "posix", "fixture executable uses a POSIX shebang")
    def test_actual_stalled_oracle_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            oracle = Path(tmp) / "oracle"
            oracle.write_text(
                "#!" + sys.executable + "\n"
                "import time\n"
                "time.sleep(0.5)\n"
                "print('ndcg_cut_20 1 1.0000\\nndcg_cut_20 all 1.0000')\n",
                encoding="utf-8",
            )
            oracle.chmod(0o700)
            with (patch.object(replay_reference, "RUNS", {"fixture.trec": ("fixture", "1.000")}),
                  patch.object(replay_reference, "require_digest"),
                  patch.object(replay_reference, "load_labels", return_value={"1": {"hit": 3}}),
                  patch.object(replay_reference, "load_rankings", return_value={"1": ["hit"]}),
                  patch.object(replay_reference, "REFERENCE_TIMEOUT_SECONDS", 0.05, create=True),
                  self.assertRaisesRegex(ValueError, "timed out")):
                replay_reference.replay(Path(tmp), oracle)

    def test_failed_oracle_returns_contextual_error(self):
        with (patch.object(replay_reference, "RUNS", {"fixture.trec": ("fixture", "1.000")}),
              patch.object(replay_reference, "require_digest"),
              patch.object(replay_reference, "load_labels", return_value={"1": {"hit": 3}}),
              patch.object(replay_reference, "load_rankings", return_value={"1": ["hit"]})):
            for error, message in (
                (subprocess.CalledProcessError(7, ["oracle"]), "exit 7"),
                (FileNotFoundError("oracle missing"), "could not start"),
            ):
                with (self.subTest(error=error),
                      patch.object(replay_reference.subprocess, "run", side_effect=error),
                      self.assertRaisesRegex(ValueError, message)):
                    replay_reference.replay(Path("fixture"), Path("oracle"))

    def test_cli_missing_inputs_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            completed = subprocess.run(
                [sys.executable, str(Path(replay_reference.__file__)),
                 str(Path(tmp) / "missing"), "--trec-eval", str(Path(tmp) / "oracle")],
                capture_output=True, text=True, timeout=5,
            )
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, "")
        self.assertIn("replay_reference:", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)


if __name__ == "__main__":
    unittest.main()
