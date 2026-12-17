"""
Atualiza checksums.json com TODOS os arquivos do release atual.

Reusável após qualquer build_layerN.py.

Uso:
    python scripts/update_checksums.py
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

DATASET_VERSION = "legal_kg_v3"
RELEASE_DIR = config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", default=str(RELEASE_DIR))
    parser.add_argument("--dataset-version", default=None,
                        help="Version label; defaults to the release dir name.")
    args = parser.parse_args()
    release = Path(args.release_dir)
    dataset_version = args.dataset_version or release.name

    checksums = {
        "version": dataset_version,
        "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
    }

    n = 0
    total_bytes = 0
    for path in sorted(release.rglob("*")):
        if not path.is_file() or path.name == "checksums.json":
            continue
        rel = str(path.relative_to(release))
        size = path.stat().st_size
        checksums["files"][rel] = {
            "sha256": sha256_file(path),
            "size_bytes": size,
        }
        n += 1
        total_bytes += size

    out = release / "checksums.json"
    out.write_text(json.dumps(checksums, indent=2, ensure_ascii=False))
    print(f"Wrote {out}")
    print(f"  {n} files, {total_bytes / 1024 / 1024:.1f} MiB")


if __name__ == "__main__":
    main()
