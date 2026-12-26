"""Download only the five pinned benchmark inputs into a local directory."""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
import urllib.request

from evaluate import CSL_REV, SHA, TECH_REV

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    try:
        args.data.mkdir(exist_ok=True, parents=True)
        for filename, expected in SHA.items():
            path = args.data / filename
            if path.exists():
                with path.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() == expected:
                        print(f"verified {filename}")
                        continue
                raise ValueError(f"{path} exists but is not the pinned version; choose a fresh directory")
            repo, rev, cap = ("csl", CSL_REV, 120_000_000) if filename.endswith(".gz") else ("tech", TECH_REV, 1_000_000)
            url = f"https://huggingface.co/datasets/neuclir/{repo}/resolve/{rev}/data/{filename}"
            temp = None
            try:
                with urllib.request.urlopen(url, timeout=45) as resp, tempfile.NamedTemporaryFile(dir=args.data, delete=False) as out:
                    temp = Path(out.name)
                    total = 0
                    checksum = hashlib.sha256()
                    while chunk := resp.read(1 << 20):
                        total += len(chunk)
                        if total > cap:
                            raise ValueError(f"size limit exceeded for {filename}")
                        checksum.update(chunk)
                        out.write(chunk)
                if checksum.hexdigest() != expected:
                    raise ValueError(f"unexpected checksum for {filename}")
                # The target may have appeared since the initial check.
                # Publish atomically without replacing any existing entry;
                # the temp file is in the same directory and cleaned below.
                try:
                    path.hardlink_to(temp)
                except FileExistsError as exc:
                    raise ValueError(f"{path} already exists; preserved existing file") from exc
                print(f"downloaded and verified {filename}")
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
    except (OSError, ValueError) as exc:
        print(f"fetch_data: {exc}", file=sys.stderr)
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
