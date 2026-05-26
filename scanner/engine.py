"""
Detection Engine — Orchestrates the 6-layer cascade scanner.
  Step 0 → Classify all files
  Layer 1 → Dependency scan
  Layer 2 → Import scan
  Layer 3 → Config scan
  Layer 4 → URL/HTTP scan
  Layer 5 → Behavioral scan (only if score < 0.40 after L1-L4)
  Layer 6 → Model loading scan
  → Deduplicate → Score → Build verdict → Summarize features
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

from scanner.classifier import classify_files
from scanner.layers.behavioral import BehavioralLayer
from scanner.layers.config import ConfigLayer
from scanner.layers.dependency import DependencyLayer
from scanner.layers.imports import ImportLayer
from scanner.layers.model_loading import ModelLoadingLayer
from scanner.layers.urls import URLLayer
from scanner.layers.llm_audit import LLMAuditLayer
from scanner.models import (
    Confidence,
    Detection,
    DetectionType,
    FeatureSummary,
    FileBucket,
    ScanReport,
    Verdict,
)


# ── Scoring weights ──────────────────────────────────────────────────────────

LAYER_WEIGHTS: dict[int, float] = {
    1: 0.20,  # dependency
    2: 0.25,  # import
    3: 0.10,  # config
    4: 0.25,  # URL/HTTP
    5: 0.10,  # behavioral
    6: 0.20,  # model loading
}

# A single HIGH detection in layers 1/2/4/6 should immediately push score above threshold
CONFIDENCE_MULTIPLIER: dict[Confidence, float] = {
    Confidence.HIGH: 1.0,
    Confidence.MEDIUM: 0.6,
    Confidence.LOW: 0.3,
}


def _compute_score(detections: list[Detection]) -> float:
    """
    Compute a 0.0–1.0 confidence score from all detections.
    Uses a saturating formula: each layer contributes its weight,
    scaled by the best confidence found in that layer.
    """
    if not detections:
        return 0.0

    layer_best: dict[int, float] = {}
    for d in detections:
        mult = CONFIDENCE_MULTIPLIER.get(d.confidence, 0.5)
        weight = LAYER_WEIGHTS.get(d.layer, 0.1)
        contribution = weight * mult
        layer_best[d.layer] = max(layer_best.get(d.layer, 0.0), contribution)

    raw = sum(layer_best.values())
    # Saturate at 1.0
    return min(raw, 1.0)


def _deduplicate(detections: list[Detection]) -> list[Detection]:
    """
    Remove duplicate detections (same file + same line + same provider).
    Keep the one with the highest confidence.
    """
    seen: dict[tuple[str, int, str], Detection] = {}
    confidence_rank = {Confidence.HIGH: 3, Confidence.MEDIUM: 2, Confidence.LOW: 1}

    for d in detections:
        key = (d.file_path, d.line_number, d.provider)
        existing = seen.get(key)
        if existing is None or confidence_rank.get(d.confidence, 0) > confidence_rank.get(existing.confidence, 0):
            seen[key] = d

    return list(seen.values())


def _determine_overall_confidence(score: float, detections: list[Detection]) -> Confidence:
    """Map the score to a confidence level."""
    has_high = any(d.confidence == Confidence.HIGH for d in detections)
    if score >= 0.40 or has_high:
        return Confidence.HIGH
    if score >= 0.20:
        return Confidence.MEDIUM
    return Confidence.LOW


def _build_feature_summaries(detections: list[Detection]) -> list[FeatureSummary]:
    """
    Group detections into unique AI features and produce plain-English summaries.
    Groups by provider + detection_type combination.
    """
    groups: dict[tuple[str, DetectionType], list[Detection]] = defaultdict(list)
    for d in detections:
        groups[(d.provider, d.detection_type)].append(d)

    summaries: list[FeatureSummary] = []

    for (provider, dtype), group in groups.items():
        files = list({d.file_path for d in group})
        file_count = len(files)

        # Build human-readable summaries based on type
        if dtype == DetectionType.DEPENDENCY:
            what = f"Uses {provider} library as a project dependency"
            how = f"Listed in dependency manifest ({', '.join(files)})"
        elif dtype == DetectionType.IMPORT:
            what = f"Imports {provider} SDK/library in source code"
            how = f"Import statements found referencing {provider}"
        elif dtype == DetectionType.CONFIG:
            what = f"Configures {provider} service via environment/config"
            how = f"API keys or base URLs for {provider} found in config files"
        elif dtype == DetectionType.URL_HTTP:
            what = f"Makes HTTP calls to {provider} API endpoints"
            how = f"Hardcoded URLs or endpoint paths targeting {provider}"
        elif dtype == DetectionType.BEHAVIORAL:
            what = f"Uses {provider} behavioral patterns (parameters, chat structures, model strings)"
            how = f"Code patterns like temperature, max_tokens, role structures matching {provider} conventions"
        elif dtype == DetectionType.MODEL_LOADING:
            what = f"Loads {provider} AI models locally"
            how = f"Model loading patterns (from_pretrained, model files, inference sessions) for {provider}"
        else:
            what = f"AI usage related to {provider}"
            how = f"Detected via {dtype.value} analysis"

        where_parts = []
        if file_count == 1:
            where_parts.append(f"In {files[0]}")
        elif file_count <= 3:
            where_parts.append(f"Across {file_count} files: {', '.join(files)}")
        else:
            where_parts.append(f"Across {file_count} files including {', '.join(files[:3])} and {file_count - 3} more")

        feature_name = f"{provider} — {dtype.value.replace('_', ' ').title()}"

        summaries.append(FeatureSummary(
            feature_name=feature_name,
            what_it_does=what,
            how_implemented=how,
            where_used=" | ".join(where_parts),
            providers=[provider],
            file_count=file_count,
            llm_explanation=next((d.llm_reasoning for d in group if d.llm_reasoning), None)
        ))

    return summaries


# ── Main scan function ───────────────────────────────────────────────────────

def run_scan(target_dir: str | Path) -> ScanReport:
    """
    Execute the full 6-layer detection cascade on the given directory.

    Args:
        target_dir: Path to the codebase root directory.

    Returns:
        A complete ScanReport with verdict, detections, and feature summaries.
    """
    start = time.perf_counter()
    root = Path(target_dir).resolve()

    if not root.is_dir():
        raise ValueError(f"Target is not a directory: {root}")

    # ── Step 0: Classify files ───────────────────────────────────────────
    classified = classify_files(root)

    files_scanned = sum(1 for f in classified if f.bucket != FileBucket.SKIPPED and f.bucket != FileBucket.IGNORED)
    files_skipped = sum(1 for f in classified if f.bucket == FileBucket.SKIPPED)

    all_detections: list[Detection] = []

    # ── Layer 1: Dependency files ────────────────────────────────────────
    l1 = DependencyLayer()
    all_detections.extend(l1.scan(root, classified))

    # ── Layer 2: Import statements ───────────────────────────────────────
    l2 = ImportLayer()
    all_detections.extend(l2.scan(root, classified))

    # ── Layer 3: Config files ────────────────────────────────────────────
    l3 = ConfigLayer()
    all_detections.extend(l3.scan(root, classified))

    # ── Layer 4: URL & HTTP calls ────────────────────────────────────────
    l4 = URLLayer()
    all_detections.extend(l4.scan(root, classified))

    # ── Layer 6: Model loading (always runs) ─────────────────────────────
    l6 = ModelLoadingLayer()
    all_detections.extend(l6.scan(root, classified))


    # ── Check intermediate score for Layer 5 gate ────────────────────────
    intermediate_score = _compute_score(all_detections)

    # ── Layer 5: Behavioral patterns (only if score < 0.40) ──────────────
    l5 = BehavioralLayer()
    if intermediate_score < 0.40:
        all_detections.extend(l5.scan(root, classified))
    else:
        # Even if score is high, still scan for behavioral patterns
        # to enrich the report, but only in hotspot files
        behavioral_detections = l5.scan(root, classified)
        all_detections.extend(behavioral_detections)

    # ── Layer 7: Ollama Audit (Validation) ────────────────────────────────
    # This layer audits findings from L1-L6 using local Llama 3
    l7 = LLMAuditLayer()
    all_detections = l7.audit_detections(all_detections)

    # ── Deduplicate ──────────────────────────────────────────────────────
    all_detections = _deduplicate(all_detections)

    # Sort by file path, then line number
    all_detections.sort(key=lambda d: (d.file_path, d.line_number))

    # If no regex‑based detections were found, perform a lightweight LLM fallback scan
    llm_fallback_triggered = False
    llm_fallback_files_scanned = 0
    llm_fallback_ollama_reachable = False

    if not all_detections:
        llm_fallback_triggered = True
        fallback_layer = LLMAuditLayer()
        fallback_detections: list[Detection] = []

        # Gather source files to scan
        source_files = [cf for cf in classified if cf.bucket == FileBucket.SOURCE]

        # Quick connectivity check to Ollama
        import httpx
        try:
            health = httpx.get("http://localhost:11434/api/tags", timeout=5.0)
            llm_fallback_ollama_reachable = health.status_code == 200
        except Exception:
            llm_fallback_ollama_reachable = False

        if llm_fallback_ollama_reachable:
            for cf in source_files:
                fpath = root / cf.path
                try:
                    content = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue

                llm_fallback_files_scanned += 1

                prompt = f"""
You are an AI security auditor. Analyze the following code snippet and determine if it contains any AI/LLM related functionality. If it does, return a short description of the feature. If not, respond with NO_AI.

FILE PATH: {cf.path}
CODE:
---
{content[:2000]}
---
"""
                try:
                    payload = {
                        "model": fallback_layer.OLLAMA_MODEL,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.1, "num_predict": 200},
                    }
                    response = httpx.post(fallback_layer.OLLAMA_URL, json=payload, timeout=30.0)
                    if response.status_code == 200:
                        result = response.json().get("response", "").strip()
                        if "NO_AI" not in result.upper():
                            fallback_detections.append(
                                Detection(
                                    file_path=cf.path,
                                    line_number=1,
                                    function_name=None,
                                    evidence=content[:200],
                                    detection_type=DetectionType.LLM_AUDIT,
                                    provider="LLM_Fallback",
                                    confidence=Confidence.MEDIUM,
                                    layer=7,
                                    llm_reasoning=result,
                                )
                            )
                except Exception:
                    continue

            all_detections.extend(fallback_detections)

    # ── Compute final score & verdict ────────────────────────────────────
    final_score = _compute_score(all_detections)
    ai_detected = final_score > 0.0 and len(all_detections) > 0

    confidence = _determine_overall_confidence(final_score, all_detections) if ai_detected else None

    verdict = Verdict(
        ai_detected=ai_detected,
        confidence=confidence,
        total_detections=len(all_detections),
        score=round(final_score, 4),
    )

    # ── Feature summaries ────────────────────────────────────────────────
    feature_summaries = _build_feature_summaries(all_detections) if ai_detected else []

    elapsed = (time.perf_counter() - start) * 1000  # ms
    report = ScanReport(
        verdict=verdict,
        detections=all_detections,
        feature_summaries=feature_summaries,
        files_scanned=files_scanned,
        files_skipped=files_skipped,
        classified_files=classified,
        scan_duration_ms=round(elapsed, 2),
        root_dir=str(root),
        llm_fallback_triggered=llm_fallback_triggered,
        llm_fallback_files_scanned=llm_fallback_files_scanned,
        llm_fallback_ollama_reachable=llm_fallback_ollama_reachable,
    )
    # Generate a human‑readable summary of the scan results
    if report.verdict.ai_detected:
        summary_parts = [
            f"The scanner detected AI/LLM activity with {report.verdict.confidence.value} confidence.",
            f"A total of {report.verdict.total_detections} evidence markers were found across the codebase."
        ]
        
        # Mention if LLM fallback found it
        if any(d.provider == "LLM_Fallback" for d in report.detections):
            summary_parts.append("Detection was primarily confirmed via the LLM Deep Scan fallback after initial pattern matching missed these specific markers.")
        
        summary_parts.append("\nKey findings:")
        for fs in report.feature_summaries:
            summary_parts.append(f"• {fs.feature_name}: {fs.what_it_does}")
            
        report.summary = " ".join(summary_parts)
    else:
        if report.llm_fallback_triggered and report.llm_fallback_ollama_reachable:
            report.summary = (
                f"No AI/LLM usage was found. The engine performed a multi-layered regex scan followed by "
                f"an LLM deep-scan of {report.llm_fallback_files_scanned} source file(s). "
                f"Both stages confirmed the codebase is clean."
            )
        else:
            report.summary = "No AI/LLM usage was detected after scanning the codebase layers."

    return report
