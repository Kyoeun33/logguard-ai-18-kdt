"""Keep existing cache identities for a verified filename-only module migration."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
LAYOUT = json.loads(Path(__file__).with_name("source_layout.json").read_text(encoding="utf8"))


def source_digest(path):
    path = Path(path).resolve()
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    record = LAYOUT.get(path.relative_to(ROOT).as_posix())
    if record and actual == record["renamed_sha256"]:
        return record["original_sha256"]
    return actual


def source_name(path, base):
    path = Path(path).resolve()
    record = LAYOUT.get(path.relative_to(ROOT).as_posix())
    original = ROOT / record["original"] if record else path
    return original.relative_to(Path(base).resolve()).as_posix()


def source_files(directory):
    return sorted(p for p in Path(directory).rglob("*.py")
                  if p.resolve() != Path(__file__).resolve())
