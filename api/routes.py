"""
FastAPI routes for the AI Feature Detector API.

Endpoints:
  POST /scan/local       — Scan a local directory path
  POST /scan/upload      — Upload a ZIP file and scan it
  POST /scan/github      — Clone a GitHub repo and scan it
  GET  /health           — Health check
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from scanner.engine import run_scan
from scanner.models import ScanReport

router = APIRouter(prefix="/scan", tags=["scan"])


# ── Request models ───────────────────────────────────────────────────────────

class LocalScanRequest(BaseModel):
    path: str = Field(..., description="Absolute path to the directory to scan")


class GitHubScanRequest(BaseModel):
    repo_url: str = Field(..., description="GitHub repository URL (HTTPS)")
    branch: str = Field("main", description="Branch to clone")


# ── POST /scan/local ─────────────────────────────────────────────────────────

@router.post("/local", response_model=ScanReport, summary="Scan a local directory")
async def scan_local(request: LocalScanRequest):
    """Scan a local directory for AI/LLM usage."""
    target = Path(request.path).resolve()

    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {request.path}")
    if not target.is_dir():
        raise HTTPException(status_code=400, detail=f"Path is not a directory: {request.path}")

    try:
        report = run_scan(target)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scan failed: {str(e)}")

    return report


# ── POST /scan/upload ────────────────────────────────────────────────────────

@router.post("/upload", response_model=ScanReport, summary="Upload a ZIP and scan")
async def scan_upload(file: UploadFile = File(...)):
    """Upload a ZIP file containing source code and scan for AI/LLM usage."""
    if not file.filename or not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip files are accepted")

    tmp_dir = None
    try:
        # Save uploaded file to temp location
        tmp_dir = Path(tempfile.mkdtemp(prefix="ai_detector_"))
        zip_path = tmp_dir / "upload.zip"

        with open(zip_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Extract ZIP
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir()

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        # If the ZIP contains a single root folder, scan that
        children = list(extract_dir.iterdir())
        if len(children) == 1 and children[0].is_dir():
            scan_target = children[0]
        else:
            scan_target = extract_dir

        report = run_scan(scan_target)
        return report

    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Invalid ZIP file")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scan failed: {str(e)}")
    finally:
        if tmp_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ── POST /scan/github ────────────────────────────────────────────────────────

@router.post("/github", response_model=ScanReport, summary="Clone a GitHub repo and scan")
async def scan_github(request: GitHubScanRequest):
    """Clone a public GitHub repository and scan for AI/LLM usage."""
    try:
        import git
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="GitPython is not installed. Run: pip install gitpython",
        )

    # Validate URL
    url = request.repo_url.strip()
    if not url.startswith("https://github.com/"):
        raise HTTPException(status_code=400, detail="Only public GitHub HTTPS URLs are supported")

    tmp_dir = None
    try:
        tmp_dir = Path(tempfile.mkdtemp(prefix="ai_detector_git_"))
        clone_dir = tmp_dir / "repo"

        git.Repo.clone_from(
            url,
            str(clone_dir),
            branch=request.branch,
            depth=1,  # shallow clone for speed
        )

        report = run_scan(clone_dir)
        return report

    except git.GitCommandError as e:
        raise HTTPException(status_code=400, detail=f"Git clone failed: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scan failed: {str(e)}")
    finally:
        if tmp_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
