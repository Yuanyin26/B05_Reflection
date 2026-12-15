"""Build the evaluator's ZIP from a small explicit set of runtime files."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from b05_reflection import __version__


def package(team: str, output: Path) -> Path:
    if not re.fullmatch(r"[\w.-][\w. -]{0,71}", team) or team in {".", ".."}:
        raise ValueError("Use a short team name without path separators")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{team}_代码_v{__version__}.zip"
    files = [ROOT / name for name in (".dockerignore", "Dockerfile", "requirements.txt",
                                       "run.sh", "configs/submission.toml", "src/main.py")]
    files.extend(sorted((ROOT / "src/b05_reflection").rglob("*.py")))
    with ZipFile(target, "w") as archive:
        for path in files:
            if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
                raise ValueError("Runtime sources must be local regular files")
            name = path.relative_to(ROOT).as_posix()
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = (0o100755 if name == "run.sh" else 0o100644) << 16
            content = path.read_bytes().replace(b"\r\n", b"\n")
            if b"-----BEGIN PRIVATE KEY" in content or re.search(rb"\bsk-[A-Za-z0-9_.-]{20,}", content):
                raise ValueError(f"Unexpected credential in {name}")
            archive.writestr(entry, content, compress_type=ZIP_DEFLATED)
    with ZipFile(target) as archive:
        if archive.testzip() or len(archive.namelist()) != len(files):
            raise ValueError("ZIP verification failed")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", required=True, help="Team name for the archive filename")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/submission")
    args = parser.parse_args()
    archive = package(args.team, args.out_dir)
    print(archive)
    print("SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
