"""Offline tests of download integrity and non-overwrite semantics."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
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
