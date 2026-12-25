"""Restore the large inputs for the offline replay using Python 3.11."""

import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile

from reproduce import ROOT, verify_files


def unpack():
    parts = []
    for line in (ROOT / "archives/SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file():
            raise SystemExit(f"Missing {name}. Restore the file from this branch and retry.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise SystemExit(f"Checksum mismatch in {name}. Restore it and retry.")
        parts.append(path)
    print(f"Verified {len(parts)} archives.", flush=True)

    # A member must be a regular file listed in the original replay manifest.
    allowed = {line.split("  ", 1)[1] for line in (ROOT / "SHA256SUMS").read_text().splitlines()}
    restored = 0
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".unpack-") as tmp:
        pending = Path(tmp) / "member"
        for path in parts:
            print(f"Unpacking {path.name}", flush=True)
            with tarfile.open(path, "r:gz") as archive:
                for member in archive:
                    target = ROOT / member.name
                    if (not member.isfile() or member.name not in allowed
                            or not target.is_relative_to(ROOT / "reports")
                            or target.resolve() != target):
                        raise SystemExit(f"Unexpected entry in {path.name}: {member.name}")
                    if target.is_file():
                        continue  # Leave existing files intact and verify them below.
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as src, pending.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    pending.rename(target)
                    restored += 1
    print(f"Restored {restored:,} files. Checking all replay inputs...")
    verify_files()


if __name__ == "__main__":
    try:
        unpack()
    except (OSError, tarfile.TarError, EOFError) as exc:
        raise SystemExit(f"Unpacking failed: {exc}") from exc
