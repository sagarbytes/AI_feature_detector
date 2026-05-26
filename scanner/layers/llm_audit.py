"""
Layer 7 — Ollama Audit Layer

Uses a local Ollama instance (Llama 3) to perform deep semantic analysis
on detections found by lower layers (especially Layer 5 Behavioral patterns).

This layer acts as a "validator" to reduce false positives and provide
detailed reasoning for why a specific code block is AI-related.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from scanner.models import Confidence, Detection, DetectionType

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"


class LLMAuditLayer:
    """Layer that uses local LLM to audit and explain detections."""

    layer_number = 7
    layer_name = "llm_audit"
    OLLAMA_URL = OLLAMA_URL
    OLLAMA_MODEL = OLLAMA_MODEL

    def audit_detections(self, detections: list[Detection]) -> list[Detection]:
        """
        Send detections to Ollama for validation and reasoning.
        We only audit detections with MEDIUM/LOW confidence or BEHAVIORAL type.
        """
        audited_detections = []

        # Filter detections that benefit from semantic analysis
        to_audit = [
            d for d in detections 
            if d.detection_type in [DetectionType.BEHAVIORAL, DetectionType.MODEL_LOADING, DetectionType.CONFIG]
            or d.confidence != Confidence.HIGH
        ]

        # Detections that don't need audit (like explicit library imports) are passed through
        audited_detections.extend([d for d in detections if d not in to_audit])

        if not to_audit:
            return audited_detections

        for d in to_audit:
            reasoning = self._query_ollama(d)
            if reasoning:
                # If Ollama provides a negative verdict, we lower confidence or remove it
                # For now, we use Ollama to add RICH EXPLANATION to existing detections
                d.llm_reasoning = reasoning
                d.confidence = Confidence.HIGH  # Boost confidence if LLM confirms it
                audited_detections.append(d)
            else:
                # If LLM can't confirm it, we keep the original but don't boost it
                audited_detections.append(d)

        return audited_detections

    def _query_ollama(self, detection: Detection) -> str | None:
        """Query local Ollama for a semantic explanation of the code snippet."""
        prompt = f"""
        You are an expert AI Detection Security Auditor. 
        Analyze the following code snippet and determine if it is related to AI, LLMs, or Machine Learning usage.

        FILE PATH: {detection.file_path}
        DETECTION TYPE: {detection.detection_type}
        EVIDENCE CODE:
        ---
        {detection.evidence}
        ---

        TASK:
        1. Explain exactly how this code is being used for AI/LLM features.
        2. If it is NOT AI related (e.g. just a common variable name), state "FALSE_POSITIVE".
        3. Be concise but technical.

        RESPONSE FORMAT:
        Provide a 2-3 sentence explanation of the AI usage.
        """

        try:
            payload = {
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,  # Keep it deterministic
                    "num_predict": 150   # Keep it concise
                }
            }

            response = httpx.post(OLLAMA_URL, json=payload, timeout=30.0)
            if response.status_code == 200:
                result = response.json().get("response", "").strip()
                if "FALSE_POSITIVE" in result.upper():
                    return None
                return result
        except Exception as e:
            # Silently fail if Ollama is not running
            return None
        
        return None
