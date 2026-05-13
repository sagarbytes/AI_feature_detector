"""
Step 0 — File Classifier

Classifies every file in the target directory into buckets:
  SKIPPED  → vendor/, node_modules/, .git/, dist/, build/, files > 500 KB, binary
  Bucket 1 → dependency files  (go.mod, package.json, requirements.txt …)
  Bucket 2 → source files      (.py, .go, .js, .ts, .rs, .java, .rb, .php …)
  Bucket 3 → config files      (.env.example, config.yaml, docker-compose.yml …)
  Bucket 4 → ignored           (everything else)
"""

from __future__ import annotations

import os
from pathlib import Path

from scanner.models import ClassifiedFile, FileBucket

# ── Constants ────────────────────────────────────────────────────────────────

MAX_FILE_SIZE_BYTES = 500 * 1024  # 500 KB

SKIP_DIRS: set[str] = {
    "vendor", "node_modules", ".git", "dist", "build",
    "__pycache__", ".venv", "venv", "env", ".tox",
    ".mypy_cache", ".pytest_cache", ".eggs", "*.egg-info",
    ".next", ".nuxt", "target",  # Rust / Java build output
}

# ── Bucket 1: Dependency files ───────────────────────────────────────────────
DEP_FILE_NAMES: set[str] = {
    "go.mod", "go.sum",
    "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "requirements.txt", "requirements-dev.txt", "Pipfile", "Pipfile.lock",
    "pyproject.toml", "setup.py", "setup.cfg", "poetry.lock",
    "Cargo.toml", "Cargo.lock",
    "pom.xml", "build.gradle", "build.gradle.kts",
    "Gemfile", "Gemfile.lock",
    "composer.json", "composer.lock",
    "mix.exs", "mix.lock",
    "pubspec.yaml", "pubspec.lock",
}

# ── Bucket 2: Source file extensions ─────────────────────────────────────────
SOURCE_EXTENSIONS: set[str] = {
    ".py", ".go", ".js", ".jsx", ".ts", ".tsx",
    ".rs", ".java", ".kt", ".kts",
    ".rb", ".php", ".ex", ".exs",
    ".swift", ".m", ".mm",
    ".c", ".cpp", ".cc", ".h", ".hpp",
    ".cs", ".fs", ".fsx",
    ".scala", ".clj", ".cljs",
    ".dart", ".lua", ".r", ".R",
    ".jl",  # Julia
    ".zig", ".nim",
    ".vue", ".svelte",
    ".mjs", ".cjs",
}

# ── Bucket 3: Config file patterns ──────────────────────────────────────────
CONFIG_FILE_NAMES: set[str] = {
    ".env", ".env.example", ".env.sample", ".env.local", ".env.development",
    "config.yaml", "config.yml", "config.json", "config.toml",
    "docker-compose.yml", "docker-compose.yaml",
    "docker-compose.dev.yml", "docker-compose.prod.yml",
    "Dockerfile",
    "appsettings.json", "appsettings.Development.json",
    "application.properties", "application.yml",
    ".envrc",
    "serverless.yml", "serverless.yaml",
    "terraform.tfvars",
    "vercel.json", "netlify.toml",
    "fly.toml", "render.yaml",
    "wrangler.toml",
}

CONFIG_EXTENSIONS: set[str] = {
    ".env", ".cfg", ".ini",
}

BINARY_EXTENSIONS: set[str] = {
    ".exe", ".dll", ".so", ".dylib", ".a", ".o",
    ".bin", ".dat", ".db", ".sqlite", ".sqlite3",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".svg", ".webp",
    ".mp3", ".mp4", ".avi", ".mov", ".wav",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".woff", ".woff2", ".ttf", ".eot",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".wasm",
    ".class", ".pyc", ".pyo",
}


# ── Classifier ───────────────────────────────────────────────────────────────

def _should_skip_dir(dirname: str) -> bool:
    """Return True if this directory name matches a skip pattern."""
    lower = dirname.lower()
    if lower in SKIP_DIRS:
        return True
    # Catch *.egg-info directories
    if lower.endswith(".egg-info"):
        return True
    return False


def _is_binary(path: Path) -> bool:
    """Quick binary check: extension-based + null-byte sniff."""
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with open(path, "rb") as f:
            chunk = f.read(8192)
            if b"\x00" in chunk:
                return True
    except (OSError, PermissionError):
        return True
    return False


def classify_files(root_dir: str | Path) -> list[ClassifiedFile]:
    """Walk the directory tree and classify every file."""
    root = Path(root_dir).resolve()
    results: list[ClassifiedFile] = []

    for dirpath, dirnames, filenames in os.walk(root):
        # Prune skipped directories in-place so os.walk won't descend
        dirnames[:] = [d for d in dirnames if not _should_skip_dir(d)]

        for fname in filenames:
            fpath = Path(dirpath) / fname
            rel = str(fpath.relative_to(root))

            # Size check
            try:
                size = fpath.stat().st_size
            except OSError:
                results.append(ClassifiedFile(path=rel, bucket=FileBucket.SKIPPED, reason="unreadable"))
                continue

            if size > MAX_FILE_SIZE_BYTES:
                results.append(ClassifiedFile(path=rel, bucket=FileBucket.SKIPPED, reason=f"too large ({size} bytes)"))
                continue

            # Binary check
            if _is_binary(fpath):
                results.append(ClassifiedFile(path=rel, bucket=FileBucket.SKIPPED, reason="binary file"))
                continue

            # Bucket 1 — dependency files
            if fname.lower() in {n.lower() for n in DEP_FILE_NAMES}:
                results.append(ClassifiedFile(path=rel, bucket=FileBucket.DEPENDENCY, reason="dependency manifest"))
                continue

            # Bucket 3 — config files (check before source to catch .env etc.)
            if fname.lower() in {n.lower() for n in CONFIG_FILE_NAMES}:
                results.append(ClassifiedFile(path=rel, bucket=FileBucket.CONFIG, reason="config file"))
                continue
            if fpath.suffix.lower() in CONFIG_EXTENSIONS:
                results.append(ClassifiedFile(path=rel, bucket=FileBucket.CONFIG, reason="config extension"))
                continue

            # Bucket 2 — source files
            if fpath.suffix.lower() in SOURCE_EXTENSIONS:
                results.append(ClassifiedFile(path=rel, bucket=FileBucket.SOURCE, reason="source code"))
                continue

            # Bucket 4 — everything else
            results.append(ClassifiedFile(path=rel, bucket=FileBucket.IGNORED, reason="unrecognized file type"))

    return results
