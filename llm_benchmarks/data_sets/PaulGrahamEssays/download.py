#!/usr/bin/env python3
"""Download the Needle-in-a-Haystack essay corpus (PaulGrahamEssays).

The 49 essay texts are Paul Graham's copyrighted essays and are NOT
redistributed in this repository. The canonical distribution point is the
upstream NeedleInAHaystack repository; this script downloads each file from
a pinned upstream commit and verifies it against MANIFEST.sha256.

Usage (from anywhere):
    python llm_benchmarks/data_sets/PaulGrahamEssays/download.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

# Pinned upstream commit whose file hashes match MANIFEST.sha256 exactly.
COMMIT = "73ffdd4dd2d190d9306d9162a2401ae9a067ddcf"
BASE = (
    "https://raw.githubusercontent.com/gkamradt/needle-in-a-haystack/"
    + COMMIT
    + "/PaulGrahamEssays/"
)


def main() -> int:
    here = Path(__file__).resolve().parent
    manifest = {}
    for line in (here / "MANIFEST.sha256").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        sha, name = line.split(maxsplit=1)
        manifest[name.strip("*")] = sha

    ok = True
    for name, sha in sorted(manifest.items()):
        dest = here / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
            print(f"  ok (cached) {name}")
            continue
        try:
            data = urllib.request.urlopen(BASE + name, timeout=60).read()
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"  FAIL download {name}: {e}")
            ok = False
            continue
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            print(f"  FAIL hash {name}: expected {sha[:12]}... got {got[:12]}...")
            ok = False
            continue
        dest.write_bytes(data)
        print(f"  ok {name}")

    if not ok:
        print("Some files failed; see messages above.")
        return 1
    print(f"All {len(manifest)} haystack files present and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
