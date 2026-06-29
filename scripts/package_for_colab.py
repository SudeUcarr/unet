from __future__ import annotations

import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "lane_project_colab.zip"

INCLUDE_DIRS = ["src", "configs", "scripts", "tests", "notebooks"]
INCLUDE_FILES = ["README.md", "COLAB.md", "requirements.txt", "pyproject.toml"]
EXCLUDED_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".git",
    ".idea",
    ".venv",
    "data",
    "runs",
    "outputs",
}


def should_include(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in EXCLUDED_PARTS for part in rel.parts):
        return False
    if path.is_dir():
        return True
    return path.suffix != ".pyc"


def add_tree(archive: zipfile.ZipFile, directory: Path) -> None:
    if not directory.exists():
        return
    for path in directory.rglob("*"):
        if path.is_file() and should_include(path):
            archive.write(path, path.relative_to(ROOT))


def main() -> None:
    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_name in INCLUDE_FILES:
            path = ROOT / file_name
            if path.exists() and should_include(path):
                archive.write(path, path.relative_to(ROOT))
        for dir_name in INCLUDE_DIRS:
            add_tree(archive, ROOT / dir_name)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
