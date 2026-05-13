"""
Layer 3 — Config File Scanner

Scans config files (.env.example, config.yaml, docker-compose.yml,
appsettings.json, Dockerfile, etc.) for AI-related environment variables,
API keys, and base URLs.

Confidence: MEDIUM
"""

from __future__ import annotations

import re
from pathlib import Path

from scanner.layers.base import BaseLayer
from scanner.models import ClassifiedFile, Confidence, Detection, DetectionType, FileBucket

# ── Config patterns ──────────────────────────────────────────────────────────

CONFIG_PATTERNS: list[tuple[re.Pattern, str, str]] = [
    # API key env vars
    (re.compile(r'\bOPENAI_API_KEY\b', re.IGNORECASE), "OpenAI", "OpenAI API key reference"),
    (re.compile(r'\bOPENAI_ORG(?:ANIZATION)?_ID\b', re.IGNORECASE), "OpenAI", "OpenAI org ID reference"),
    (re.compile(r'\bOPENAI_BASE_URL\b', re.IGNORECASE), "OpenAI", "OpenAI base URL config"),
    (re.compile(r'\bANTHROPIC_API_KEY\b', re.IGNORECASE), "Anthropic", "Anthropic API key reference"),
    (re.compile(r'\bGOOGLE_AI_API_KEY\b', re.IGNORECASE), "Google", "Google AI API key reference"),
    (re.compile(r'\bGEMINI_API_KEY\b', re.IGNORECASE), "Google", "Gemini API key reference"),
    (re.compile(r'\bGOOGLE_APPLICATION_CREDENTIALS\b', re.IGNORECASE), "Google", "Google credentials reference"),
    (re.compile(r'\bCOHERE_API_KEY\b', re.IGNORECASE), "Cohere", "Cohere API key reference"),
    (re.compile(r'\bHUGGINGFACE_API_KEY\b', re.IGNORECASE), "HuggingFace", "HuggingFace API key reference"),
    (re.compile(r'\bHF_TOKEN\b', re.IGNORECASE), "HuggingFace", "HuggingFace token reference"),
    (re.compile(r'\bHF_API_TOKEN\b', re.IGNORECASE), "HuggingFace", "HuggingFace API token reference"),
    (re.compile(r'\bPINECONE_API_KEY\b', re.IGNORECASE), "Pinecone", "Pinecone API key reference"),
    (re.compile(r'\bPINECONE_ENVIRONMENT\b', re.IGNORECASE), "Pinecone", "Pinecone environment config"),
    (re.compile(r'\bCHROMA_HOST\b', re.IGNORECASE), "ChromaDB", "ChromaDB host config"),
    (re.compile(r'\bOLLAMA_HOST\b', re.IGNORECASE), "Ollama", "Ollama host config"),
    (re.compile(r'\bOLLAMA_BASE_URL\b', re.IGNORECASE), "Ollama", "Ollama base URL config"),
    (re.compile(r'\bREPLICATE_API_TOKEN\b', re.IGNORECASE), "Replicate", "Replicate API token reference"),
    (re.compile(r'\bMISTRAL_API_KEY\b', re.IGNORECASE), "Mistral", "Mistral API key reference"),
    (re.compile(r'\bGROQ_API_KEY\b', re.IGNORECASE), "Groq", "Groq API key reference"),
    (re.compile(r'\bTOGETHER_API_KEY\b', re.IGNORECASE), "Together AI", "Together API key reference"),
    (re.compile(r'\bFIREWORKS_API_KEY\b', re.IGNORECASE), "Fireworks AI", "Fireworks API key reference"),
    (re.compile(r'\bAZURE_OPENAI_API_KEY\b', re.IGNORECASE), "Azure/OpenAI", "Azure OpenAI API key reference"),
    (re.compile(r'\bAZURE_OPENAI_ENDPOINT\b', re.IGNORECASE), "Azure/OpenAI", "Azure OpenAI endpoint config"),
    (re.compile(r'\bAWS_BEDROCK\b', re.IGNORECASE), "AWS Bedrock", "AWS Bedrock config"),
    (re.compile(r'\bLANGCHAIN_API_KEY\b', re.IGNORECASE), "LangChain", "LangChain API key reference"),
    (re.compile(r'\bLANGSMITH_API_KEY\b', re.IGNORECASE), "LangChain", "LangSmith API key reference"),
    (re.compile(r'\bLANGCHAIN_TRACING_V2\b', re.IGNORECASE), "LangChain", "LangChain tracing config"),
    (re.compile(r'\bWANDB_API_KEY\b', re.IGNORECASE), "Weights & Biases", "W&B API key reference"),
    (re.compile(r'\bMLFLOW_TRACKING_URI\b', re.IGNORECASE), "MLflow", "MLflow tracking config"),

    # Base URLs in config
    (re.compile(r'api\.openai\.com', re.IGNORECASE), "OpenAI", "OpenAI API URL in config"),
    (re.compile(r'api\.anthropic\.com', re.IGNORECASE), "Anthropic", "Anthropic API URL in config"),
    (re.compile(r'generativelanguage\.googleapis\.com', re.IGNORECASE), "Google", "Google AI API URL in config"),
    (re.compile(r'localhost:11434', re.IGNORECASE), "Ollama", "Ollama local server URL"),
    (re.compile(r'127\.0\.0\.1:11434', re.IGNORECASE), "Ollama", "Ollama local server URL"),

    # Docker images for AI services
    (re.compile(r'ollama/ollama', re.IGNORECASE), "Ollama", "Ollama Docker image"),
    (re.compile(r'chromadb/chroma', re.IGNORECASE), "ChromaDB", "ChromaDB Docker image"),
    (re.compile(r'qdrant/qdrant', re.IGNORECASE), "Qdrant", "Qdrant Docker image"),
    (re.compile(r'semitechnologies/weaviate', re.IGNORECASE), "Weaviate", "Weaviate Docker image"),
    (re.compile(r'milvusdb/milvus', re.IGNORECASE), "Milvus", "Milvus Docker image"),
    (re.compile(r'ghcr\.io/ggerganov/llama\.cpp', re.IGNORECASE), "llama.cpp", "llama.cpp Docker image"),
    (re.compile(r'vllm/vllm', re.IGNORECASE), "vLLM", "vLLM Docker image"),

    # Model name references in config
    (re.compile(r'\bgpt-4\b'), "OpenAI", "GPT-4 model reference"),
    (re.compile(r'\bgpt-4o\b'), "OpenAI", "GPT-4o model reference"),
    (re.compile(r'\bgpt-3\.5-turbo\b'), "OpenAI", "GPT-3.5-turbo model reference"),
    (re.compile(r'\bclaude-3\b'), "Anthropic", "Claude 3 model reference"),
    (re.compile(r'\bclaude-sonnet\b', re.IGNORECASE), "Anthropic", "Claude Sonnet model reference"),
    (re.compile(r'\bclaude-opus\b', re.IGNORECASE), "Anthropic", "Claude Opus model reference"),
    (re.compile(r'\bgemini-pro\b', re.IGNORECASE), "Google", "Gemini Pro model reference"),
    (re.compile(r'\bgemini-1\.5\b', re.IGNORECASE), "Google", "Gemini 1.5 model reference"),
    (re.compile(r'\bllama-?[23]\b', re.IGNORECASE), "Meta", "LLaMA model reference"),
    (re.compile(r'\bmistral\b', re.IGNORECASE), "Mistral", "Mistral model reference"),
    (re.compile(r'\bmixtral\b', re.IGNORECASE), "Mistral", "Mixtral model reference"),
]


class ConfigLayer(BaseLayer):
    layer_number = 3
    layer_name = "config_files"

    def scan(self, root_dir: Path, files: list[ClassifiedFile]) -> list[Detection]:
        detections: list[Detection] = []
        config_files = [f for f in files if f.bucket == FileBucket.CONFIG]

        for cf in config_files:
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

                for pattern, provider, description in CONFIG_PATTERNS:
                    if pattern.search(line):
                        snippet_lines = lines[max(0, line_idx - 1): min(len(lines), line_idx + 2)]
                        evidence = "\n".join(snippet_lines).strip()

                        detections.append(Detection(
                            file_path=cf.path,
                            line_number=line_idx,
                            function_name=None,
                            evidence=evidence,
                            detection_type=DetectionType.CONFIG,
                            provider=provider,
                            confidence=Confidence.MEDIUM,
                            layer=self.layer_number,
                        ))
                        break

        return detections
