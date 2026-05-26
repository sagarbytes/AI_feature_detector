"""
Pydantic models for the AI Feature Detection report.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enumerations ─────────────────────────────────────────────────────────────

class Confidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class DetectionType(str, Enum):
    DEPENDENCY = "dependency"
    IMPORT = "import_statement"
    CONFIG = "config_reference"
    URL_HTTP = "url_or_http_call"
    BEHAVIORAL = "behavioral_pattern"
    MODEL_LOADING = "model_loading"
    LLM_AUDIT = "llm_audit"


class FileBucket(str, Enum):
    DEPENDENCY = "dependency_file"
    SOURCE = "source_file"
    CONFIG = "config_file"
    IGNORED = "ignored"
    SKIPPED = "skipped"


# ── Detection Models ─────────────────────────────────────────────────────────

class Detection(BaseModel):
    """A single evidence of AI usage found in the codebase."""

    file_path: str = Field(..., description="Path to the file where detection occurred")
    line_number: int = Field(..., description="Line number of the detection (1-indexed)")
    function_name: Optional[str] = Field(None, description="Enclosing function/method name")
    evidence: str = Field(..., description="Exact code snippet (1-3 lines)")
    detection_type: DetectionType = Field(..., description="Category of AI usage")
    provider: str = Field(..., description="AI service provider name")
    confidence: Confidence = Field(..., description="Confidence level of the detection")
    layer: int = Field(..., description="Which detection layer found this (1-5)")
    llm_reasoning: Optional[str] = Field(None, description="Detailed reasoning from Ollama")


class FeatureSummary(BaseModel):
    """Plain-English summary of a unique AI feature found."""

    feature_name: str = Field(..., description="Short name for the AI feature")
    what_it_does: str = Field(..., description="Plain-English description of what the feature does")
    how_implemented: str = Field(..., description="How the AI feature is implemented")
    where_used: str = Field(..., description="Where in the codebase the feature is used")
    providers: list[str] = Field(default_factory=list, description="AI providers involved")
    file_count: int = Field(0, description="Number of files involved")
    llm_explanation: Optional[str] = Field(None, description="Deep explanation of this feature")


class Verdict(BaseModel):
    """Top-level verdict: is AI being used?"""

    ai_detected: bool = Field(..., description="Whether AI usage was detected")
    confidence: Optional[Confidence] = Field(None, description="Overall confidence level")
    total_detections: int = Field(0, description="Total number of detections")
    score: float = Field(0.0, description="Internal score (0.0 – 1.0)")


class ClassifiedFile(BaseModel):
    """A file that has been classified into a bucket."""

    path: str
    bucket: FileBucket
    reason: str = ""


class ScanReport(BaseModel):
    """Complete detection report returned by the engine."""

    verdict: Verdict
    detections: list[Detection] = Field(default_factory=list)
    feature_summaries: list[FeatureSummary] = Field(default_factory=list)
    files_scanned: int = Field(0, description="Total files scanned")
    files_skipped: int = Field(0, description="Total files skipped")
    classified_files: list[ClassifiedFile] = Field(default_factory=list)
    scan_duration_ms: float = Field(0.0)
    root_dir: str = Field("", description="Absolute path to codebase root")
    # A human‑readable summary of the whole scan, including overall verdict and feature details.
    summary: str = Field("", description="Comprehensive textual summary of the scan results")
    # LLM fallback cross-validation metadata
    llm_fallback_triggered: bool = Field(False, description="Whether the LLM fallback scan was triggered (no regex hits)")
    llm_fallback_files_scanned: int = Field(0, description="Number of source files the LLM fallback scanned")
    llm_fallback_ollama_reachable: bool = Field(False, description="Whether the Ollama server was reachable during fallback")
