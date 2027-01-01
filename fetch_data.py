"""Download only the five pinned benchmark inputs into a local directory."""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import sys
import tempfile
import urllib.request

from evaluate import CSL_REV, SHA, TECH_REV

def _same_revision(left, right):
    # Includes the path object's identity, size and observed data-change times.
    return all(getattr(left, field) == getattr(right, field)
               for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"))


def verify_existing(path, expected):
    """Return False for an absent entry; reject non-regular or unstable files."""
    try:
        initial = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(initial.st_mode):
        raise ValueError(f"{path}: expected a regular file (no symlinks or special files)")

    # POSIX nonblocking/no-follow flags guard a swap to a FIFO or symlink
    # between lstat and open. Where absent, still validate the opened file
    # before reading. This is not a general hostile-directory sandbox.
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        opened = os.fstat(source.fileno())
        if not stat.S_ISREG(opened.st_mode) or not _same_revision(initial, opened):
            raise ValueError(f"{path}: existing file changed before verification")
        actual = hashlib.file_digest(source, "sha256").hexdigest()
        final = os.fstat(source.fileno())
        try:
            current = path.lstat()
        except FileNotFoundError as exc:
            raise ValueError(f"{path}: existing file changed during verification") from exc
        if (not stat.S_ISREG(current.st_mode) or not _same_revision(opened, final)
                or not _same_revision(opened, current)):
            raise ValueError(f"{path}: existing file changed during verification")
    if actual != expected:
        raise ValueError(f"{path} exists but is not the pinned version; choose a fresh directory")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    try:
        args.data.mkdir(exist_ok=True, parents=True)
        for filename, expected in SHA.items():
            path = args.data / filename
            if verify_existing(path, expected):
                print(f"verified {filename}")
                continue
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
