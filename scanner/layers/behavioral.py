"""
Layer 5 — Behavioral Pattern Scanner

Only runs when the detection score from Layers 1-4 is below 0.40 (low confidence).
Scans source files for behavioral patterns that suggest AI usage without
explicit SDK imports or API calls.

Hotspot files (files with names containing llm_, chat_, prompt_, ai_, etc.)
are prioritized.

Confidence: MEDIUM
"""

from __future__ import annotations

import re
from pathlib import Path

from scanner.layers.base import BaseLayer
from scanner.layers.urls import _find_enclosing_function
from scanner.models import ClassifiedFile, Confidence, Detection, DetectionType, FileBucket

# ── Hotspot filename patterns (prioritized during scanning) ──────────────────

HOTSPOT_PATTERNS: list[re.Pattern] = [
    re.compile(r'(?:^|[/_])llm[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])chat[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])prompt[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])ai[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])gpt[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])openai[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])anthropic[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])gemini[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])embedding[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])vector[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])agent[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])rag[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])completion[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])model[_.]', re.IGNORECASE),
    re.compile(r'(?:^|[/_])inference[_.]', re.IGNORECASE),
]

# ── Behavioral code patterns ─────────────────────────────────────────────────
# These detect LLM usage patterns even without explicit imports.

BEHAVIORAL_PATTERNS: list[tuple[re.Pattern, str, str]] = [
    # Common LLM parameters
    (re.compile(r'\bmax_tokens\s*[=:]'), "LLM-generic", "max_tokens parameter (LLM config)"),
    (re.compile(r'\btemperature\s*[=:]\s*[0-9]'), "LLM-generic", "temperature parameter (LLM config)"),
    (re.compile(r'\btop_p\s*[=:]\s*[0-9]'), "LLM-generic", "top_p parameter (LLM config)"),
    (re.compile(r'\btop_k\s*[=:]\s*[0-9]'), "LLM-generic", "top_k parameter (LLM config)"),
    (re.compile(r'\bfrequency_penalty\s*[=:]'), "LLM-generic", "frequency_penalty (LLM config)"),
    (re.compile(r'\bpresence_penalty\s*[=:]'), "LLM-generic", "presence_penalty (LLM config)"),
    (re.compile(r'\bstop_sequences?\s*[=:]'), "LLM-generic", "stop_sequences (LLM config)"),

    # Chat message structures
    (re.compile(r"""['"]role['"]\s*:\s*['"]system['"]"""), "LLM-generic", "System role in chat message"),
    (re.compile(r"""['"]role['"]\s*:\s*['"]assistant['"]"""), "LLM-generic", "Assistant role in chat message"),
    (re.compile(r"""['"]role['"]\s*:\s*['"]user['"]"""), "LLM-generic", "User role in chat message"),
    (re.compile(r'\bsystem_prompt\b'), "LLM-generic", "system_prompt variable"),
    (re.compile(r'\bsystem_message\b'), "LLM-generic", "system_message variable"),

    # Streaming patterns
    (re.compile(r'\bstream\s*[=:]\s*True\b'), "LLM-generic", "Streaming enabled (Python)"),
    (re.compile(r'\bstream\s*:\s*true\b'), "LLM-generic", "Streaming enabled (JS/JSON)"),

    # Model name references in code
    (re.compile(r"""['"]gpt-4['"]"""), "OpenAI", "GPT-4 model string"),
    (re.compile(r"""['"]gpt-4o['"]"""), "OpenAI", "GPT-4o model string"),
    (re.compile(r"""['"]gpt-4o-mini['"]"""), "OpenAI", "GPT-4o-mini model string"),
    (re.compile(r"""['"]gpt-3\.5-turbo['"]"""), "OpenAI", "GPT-3.5-turbo model string"),
    (re.compile(r"""['"]claude-3[^'"]*['"]"""), "Anthropic", "Claude 3 model string"),
    (re.compile(r"""['"]claude-sonnet[^'"]*['"]""", re.IGNORECASE), "Anthropic", "Claude Sonnet model string"),
    (re.compile(r"""['"]claude-opus[^'"]*['"]""", re.IGNORECASE), "Anthropic", "Claude Opus model string"),
    (re.compile(r"""['"]claude-haiku[^'"]*['"]""", re.IGNORECASE), "Anthropic", "Claude Haiku model string"),
    (re.compile(r"""['"]gemini-pro['"]""", re.IGNORECASE), "Google", "Gemini Pro model string"),
    (re.compile(r"""['"]gemini-1\.5[^'"]*['"]""", re.IGNORECASE), "Google", "Gemini 1.5 model string"),
    (re.compile(r"""['"]llama[23][^'"]*['"]""", re.IGNORECASE), "Meta", "LLaMA model string"),
    (re.compile(r"""['"]mistral[^'"]*['"]""", re.IGNORECASE), "Mistral", "Mistral model string"),
    (re.compile(r"""['"]mixtral[^'"]*['"]""", re.IGNORECASE), "Mistral", "Mixtral model string"),
    (re.compile(r"""['"]deepseek[^'"]*['"]""", re.IGNORECASE), "DeepSeek", "DeepSeek model string"),

    # Embedding / vector patterns
    (re.compile(r'\btext-embedding-ada-002\b'), "OpenAI", "OpenAI embedding model"),
    (re.compile(r'\btext-embedding-3-small\b'), "OpenAI", "OpenAI embedding model"),
    (re.compile(r'\btext-embedding-3-large\b'), "OpenAI", "OpenAI embedding model"),
    (re.compile(r'\bvector_store\b'), "Vector DB", "Vector store reference"),
    (re.compile(r'\bvector_search\b'), "Vector DB", "Vector search operation"),
    (re.compile(r'\bsimilarity_search\b'), "Vector DB", "Similarity search operation"),
    (re.compile(r'\bcosine_similarity\b'), "ML-generic", "Cosine similarity computation"),
    (re.compile(r'\bsemantic_search\b'), "ML-generic", "Semantic search operation"),

    # Prompt engineering patterns
    (re.compile(r'\bprompt_template\b', re.IGNORECASE), "LLM-generic", "Prompt template usage"),
    (re.compile(r'\bfew_shot\b', re.IGNORECASE), "LLM-generic", "Few-shot prompting"),
    (re.compile(r'\bchain_of_thought\b', re.IGNORECASE), "LLM-generic", "Chain-of-thought prompting"),
    (re.compile(r'\brag_chain\b', re.IGNORECASE), "LLM-generic", "RAG chain pattern"),
    (re.compile(r'\bretrieval_chain\b', re.IGNORECASE), "LLM-generic", "Retrieval chain pattern"),

    # SDK method calls
    (re.compile(r'\.chat\.completions\.create\b'), "OpenAI", "OpenAI chat completions call"),
    (re.compile(r'\.completions\.create\b'), "OpenAI", "OpenAI completions call"),
    (re.compile(r'\.embeddings\.create\b'), "OpenAI", "OpenAI embeddings call"),
    (re.compile(r'\.images\.generate\b'), "OpenAI", "OpenAI image generation call"),
    (re.compile(r'\.messages\.create\b'), "Anthropic", "Anthropic messages call"),
    (re.compile(r'ChatOpenAI\s*\('), "LangChain/OpenAI", "LangChain ChatOpenAI instantiation"),
    (re.compile(r'ChatAnthropic\s*\('), "LangChain/Anthropic", "LangChain ChatAnthropic instantiation"),
    (re.compile(r'ChatGoogleGenerativeAI\s*\('), "LangChain/Google", "LangChain Google GenAI instantiation"),
    (re.compile(r'OpenAIEmbeddings\s*\('), "LangChain/OpenAI", "LangChain OpenAI Embeddings"),
    (re.compile(r'GenerativeModel\s*\('), "Google", "Google GenerativeModel instantiation"),
    (re.compile(r'\.generate_content\s*\('), "Google", "Google generate_content call"),
]


def _is_hotspot(path: str) -> bool:
    """Check if a file path matches hotspot naming patterns."""
    for pattern in HOTSPOT_PATTERNS:
        if pattern.search(path):
            return True
    return False


class BehavioralLayer(BaseLayer):
    layer_number = 5
    layer_name = "behavioral_patterns"

    def scan(self, root_dir: Path, files: list[ClassifiedFile]) -> list[Detection]:
        detections: list[Detection] = []
        source_files = [f for f in files if f.bucket == FileBucket.SOURCE]

        # Sort: hotspot files first
        source_files.sort(key=lambda f: (0 if _is_hotspot(f.path) else 1, f.path))

        for cf in source_files:
            fpath = root_dir / cf.path
            try:
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            lines = content.splitlines()
            for line_idx, line in enumerate(lines, start=1):
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or stripped.startswith("//"):
                    continue

                for pattern, provider, description in BEHAVIORAL_PATTERNS:
                    if pattern.search(line):
                        func_name = _find_enclosing_function(lines, line_idx)
                        snippet_lines = lines[max(0, line_idx - 1): min(len(lines), line_idx + 2)]
                        evidence = "\n".join(snippet_lines).strip()

                        detections.append(Detection(
                            file_path=cf.path,
                            line_number=line_idx,
                            function_name=func_name,
                            evidence=evidence,
                            detection_type=DetectionType.BEHAVIORAL,
                            provider=provider,
                            confidence=Confidence.MEDIUM,
                            layer=self.layer_number,
                        ))
                        break

        return detections
