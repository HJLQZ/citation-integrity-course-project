"""Create a compact, auditable course-project reproduction archive."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "paper" / "deliverables" / "citation_integrity_reproduction_20261231.zip"
MANIFEST = ROOT / "paper" / "deliverables" / "package_manifest.json"
INCLUDE = (
    "README_复现材料.md",
    "requirements_document.txt",
    "requirements_reproduction.txt",
    "configs",
    "data",
    "logs",
    "paper",
    "results",
    "sources",
    "src",
    "upstream/Citation-Integrity",
)
EXCLUDED_PARTS = {".venv", ".git", "__pycache__", "tmp", "work", "models"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".ckpt", ".safetensors", ".bin", ".pt", ".pid"}
EXCLUDED_NAMES = {ARCHIVE.name, MANIFEST.name}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_files() -> list[Path]:
    files: list[Path] = []
    for item in INCLUDE:
        path = ROOT / item
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = sorted(p for p in path.rglob("*") if p.is_file())
        else:
            raise FileNotFoundError(path)
        for candidate in candidates:
            relative = candidate.relative_to(ROOT)
            if any(part in EXCLUDED_PARTS for part in relative.parts):
                continue
            if candidate.name in EXCLUDED_NAMES or candidate.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            if candidate.name.startswith("remaining_training_estimate_"):
                continue
            files.append(candidate)
    return sorted(set(files), key=lambda p: p.relative_to(ROOT).as_posix())


def build() -> dict[str, object]:
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    temporary = ARCHIVE.with_suffix(ARCHIVE.suffix + ".tmp")
    files = selected_files()
    prefix = "citation_integrity_reproduction_20261231"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            bundle.write(path, f"{prefix}/{relative}")
    temporary.replace(ARCHIVE)
    result: dict[str, object] = {
        "archive": str(ARCHIVE.resolve()),
        "sha256": sha256(ARCHIVE),
        "archive_bytes": ARCHIVE.stat().st_size,
        "included_file_count": len(files),
        "excluded": ["virtual environment", "temporary workspaces", "model checkpoints and weight files", "stale time-estimate snapshots"],
        "top_level_prefix": prefix,
        "contents": [path.relative_to(ROOT).as_posix() for path in files],
    }
    MANIFEST.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
