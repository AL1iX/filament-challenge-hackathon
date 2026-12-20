"""Verify the frozen inference files, plus report and results."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
expected = json.loads((root/"evaluation/freeze.json").read_text(encoding="utf-8"))["files"]
expected.update(json.loads((root/"checksums.json").read_text(encoding="utf-8")))
for name,reference in expected.items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=reference:
        raise SystemExit(f"Checksum mismatch: {name}")
print("Verified",len(expected),"files")

