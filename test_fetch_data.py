"""Offline tests of download integrity and non-overwrite semantics."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import fetch_data


class DownloadTests(unittest.TestCase):
    def run_download(self, directory, response):
        data = b"pinned fixture bytes"
        with patch.object(fetch_data, "SHA", {"eng.tsv": sha256(data).hexdigest()}), \
                patch("sys.argv", ["fetch_data.py", str(directory)]), \
                patch.object(fetch_data.urllib.request, "urlopen", side_effect=response), \
                redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            status = fetch_data.main()
        return status, out.getvalue(), err.getvalue()

    def test_refuses_destination_created_while_downloading(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            target = directory / "eng.tsv"
            original = b"unrelated data added while download was in progress"
            def response(*args, **kwargs):
                target.write_bytes(original)
                return BytesIO(b"pinned fixture bytes")

            status, out, err = self.run_download(directory, response)
            self.assertEqual(status, 2, out + err)
            self.assertEqual(target.read_bytes(), original)
            self.assertEqual(list(directory.iterdir()), [target])
            self.assertIn("already exists", err.lower())

    def test_verified_download_installs_new_file_and_removes_temp(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            status, out, err = self.run_download(directory, lambda *_a, **_kw: BytesIO(b"pinned fixture bytes"))
            target = directory / "eng.tsv"
            self.assertEqual(status, 0, err)
            self.assertEqual(target.read_bytes(), b"pinned fixture bytes")
            self.assertEqual(list(directory.iterdir()), [target])
            self.assertIn("downloaded and verified", out)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires a named pipe")
    def test_cli_rejects_existing_fifo_without_blocking(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            target = directory / "eng.tsv"
            os.mkfifo(target)
            run = subprocess.run(
                [sys.executable, str(Path(fetch_data.__file__)), root],
                capture_output=True, text=True, timeout=2)
            self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
            self.assertIn("regular file", run.stderr)
            self.assertEqual(run.stdout, "")
            self.assertTrue(target.is_fifo())

    @unittest.skipUnless(os.name == "posix", "requires local symlinks")
    def test_rejects_existing_symlinks_without_reading_or_downloading(self):
        for target_exists in (True, False):
            with self.subTest(target_exists=target_exists), tempfile.TemporaryDirectory() as root:
                directory = Path(root)
                other = directory / "other"
                if target_exists:
                    other.write_bytes(b"pinned fixture bytes")
                target = directory / "eng.tsv"
                target.symlink_to(other)
                status, out, err = self.run_download(
                    directory, lambda *_a, **_kw: self.fail("unexpected download"))
                self.assertEqual(status, 2, out + err)
                self.assertIn("regular file", err)
                self.assertTrue(target.is_symlink())
                if target_exists:
                    self.assertEqual(other.read_bytes(), b"pinned fixture bytes")

    def test_existing_verified_regular_file_needs_no_download(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            target = directory / "eng.tsv"
            target.write_bytes(b"pinned fixture bytes")
            status, out, err = self.run_download(
                directory, lambda *_a, **_kw: self.fail("unexpected download"))
            self.assertEqual(status, 0, err)
            self.assertIn("verified eng.tsv", out)
            self.assertEqual(target.read_bytes(), b"pinned fixture bytes")

    @unittest.skipUnless(os.name == "posix", "requires replacing an open file")
    def test_existing_path_replaced_during_digest_is_not_verified(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            target = directory / "eng.tsv"
            target.write_bytes(b"pinned fixture bytes")
            actual_digest = fetch_data.hashlib.file_digest

            def replace_after_read(source, algorithm):
                digest = actual_digest(source, algorithm)
                replacement = directory / "replacement"
                replacement.write_bytes(b"unrelated replacement")
                replacement.replace(target)
                return digest

            with patch.object(fetch_data.hashlib, "file_digest", side_effect=replace_after_read):
                status, out, err = self.run_download(
                    directory, lambda *_a, **_kw: self.fail("unexpected download"))
            self.assertEqual(status, 2, out + err)
            self.assertNotIn("verified eng.tsv", out)
            self.assertIn("changed", err)
            self.assertEqual(target.read_bytes(), b"unrelated replacement")
