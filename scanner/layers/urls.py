"""
Layer 4 — URL & HTTP Call Scanner

Scans full source files for hardcoded AI API URLs and HTTP client calls
that target AI service endpoints.

Confidence: HIGH
"""

from __future__ import annotations

import re
from pathlib import Path

from scanner.layers.base import BaseLayer
from scanner.models import ClassifiedFile, Confidence, Detection, DetectionType, FileBucket

# ── URL and HTTP patterns ────────────────────────────────────────────────────

URL_PATTERNS: list[tuple[re.Pattern, str, str]] = [
    # OpenAI
    (re.compile(r'api\.openai\.com'), "OpenAI", "OpenAI API endpoint"),
    (re.compile(r'/v1/chat/completions'), "OpenAI-compatible", "Chat completions endpoint"),
    (re.compile(r'/v1/completions'), "OpenAI-compatible", "Completions endpoint"),
    (re.compile(r'/v1/embeddings'), "OpenAI-compatible", "Embeddings endpoint"),
    (re.compile(r'/v1/images/generations'), "OpenAI", "Image generation endpoint"),
    (re.compile(r'/v1/audio/transcriptions'), "OpenAI", "Audio transcription endpoint (Whisper)"),
    (re.compile(r'/v1/audio/speech'), "OpenAI", "Text-to-speech endpoint"),
    (re.compile(r'/v1/moderations'), "OpenAI", "Moderation endpoint"),
    (re.compile(r'/v1/fine_tuning'), "OpenAI", "Fine-tuning endpoint"),
    (re.compile(r'/v1/assistants'), "OpenAI", "Assistants API endpoint"),
    (re.compile(r'/v1/threads'), "OpenAI", "Threads API endpoint"),

    # Anthropic
    (re.compile(r'api\.anthropic\.com'), "Anthropic", "Anthropic API endpoint"),
    (re.compile(r'/v1/messages'), "Anthropic", "Anthropic Messages API endpoint"),

    # Google
    (re.compile(r'generativelanguage\.googleapis\.com'), "Google", "Google Generative Language API"),
    (re.compile(r'aiplatform\.googleapis\.com'), "Google", "Vertex AI endpoint"),
    (re.compile(r'us-central1-aiplatform\.googleapis\.com'), "Google", "Vertex AI regional endpoint"),

    # Cohere
    (re.compile(r'api\.cohere\.ai'), "Cohere", "Cohere API endpoint"),
    (re.compile(r'api\.cohere\.com'), "Cohere", "Cohere API endpoint"),

    # HuggingFace
    (re.compile(r'api-inference\.huggingface\.co'), "HuggingFace", "HuggingFace Inference API"),
    (re.compile(r'huggingface\.co/api'), "HuggingFace", "HuggingFace API"),

    # Ollama
    (re.compile(r'localhost:11434'), "Ollama", "Ollama local server"),
    (re.compile(r'127\.0\.0\.1:11434'), "Ollama", "Ollama local server"),
    (re.compile(r'/api/generate\b'), "Ollama", "Ollama generate endpoint"),
    (re.compile(r'/api/chat\b'), "Ollama", "Ollama chat endpoint"),
    (re.compile(r'/api/embeddings\b'), "Ollama", "Ollama embeddings endpoint"),

    # Replicate
    (re.compile(r'api\.replicate\.com'), "Replicate", "Replicate API endpoint"),

    # Together AI
    (re.compile(r'api\.together\.xyz'), "Together AI", "Together AI endpoint"),
    (re.compile(r'api\.together\.ai'), "Together AI", "Together AI endpoint"),

    # Fireworks
    (re.compile(r'api\.fireworks\.ai'), "Fireworks AI", "Fireworks AI endpoint"),

    # Groq
    (re.compile(r'api\.groq\.com'), "Groq", "Groq API endpoint"),

    # Mistral
    (re.compile(r'api\.mistral\.ai'), "Mistral", "Mistral API endpoint"),

    # Azure OpenAI
    (re.compile(r'\.openai\.azure\.com'), "Azure/OpenAI", "Azure OpenAI endpoint"),
    (re.compile(r'cognitiveservices\.azure\.com'), "Azure AI", "Azure Cognitive Services endpoint"),

    # AWS Bedrock
    (re.compile(r'bedrock-runtime\.\w+-\w+-\d+\.amazonaws\.com'), "AWS Bedrock", "AWS Bedrock runtime endpoint"),
    (re.compile(r'bedrock\.\w+-\w+-\d+\.amazonaws\.com'), "AWS Bedrock", "AWS Bedrock endpoint"),

    # Pinecone
    (re.compile(r'\.pinecone\.io'), "Pinecone", "Pinecone endpoint"),
    (re.compile(r'\.svc\.aped\.pinecone\.io'), "Pinecone", "Pinecone vector endpoint"),

    # Weaviate
    (re.compile(r'\.weaviate\.network'), "Weaviate", "Weaviate cloud endpoint"),

    # Stability AI
    (re.compile(r'api\.stability\.ai'), "Stability AI", "Stability AI endpoint"),

    # Perplexity
    (re.compile(r'api\.perplexity\.ai'), "Perplexity", "Perplexity API endpoint"),

    # DeepSeek
    (re.compile(r'api\.deepseek\.com'), "DeepSeek", "DeepSeek API endpoint"),
]


def _find_enclosing_function(lines: list[str], target_line: int) -> str | None:
    """
    Walk backwards from target_line to find the enclosing function/method name.
    Works for Python, JS/TS, Go, Rust, Java, etc.
    """
    func_patterns = [
        re.compile(r'^\s*(?:async\s+)?def\s+(\w+)\s*\('),          # Python
        re.compile(r'^\s*(?:async\s+)?function\s+(\w+)\s*\('),     # JS
        re.compile(r'^\s*(?:export\s+)?(?:async\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\('),  # JS arrow
        re.compile(r'^\s*(?:export\s+)?(?:async\s+)?(\w+)\s*\(.*\)\s*[:{]'),  # JS method / TS
        re.compile(r'^\s*func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)\s*\('),  # Go
        re.compile(r'^\s*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)'),     # Rust
        re.compile(r'^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:\w+\s+)?(\w+)\s*\('),  # Java
    ]

    for i in range(target_line - 1, max(target_line - 50, -1), -1):
        if i < 0 or i >= len(lines):
            continue
        for fp in func_patterns:
            m = fp.match(lines[i])
            if m:
                return m.group(1)
    return None


class URLLayer(BaseLayer):
    layer_number = 4
    layer_name = "url_and_http_calls"

    def scan(self, root_dir: Path, files: list[ClassifiedFile]) -> list[Detection]:
        detections: list[Detection] = []
        source_files = [f for f in files if f.bucket == FileBucket.SOURCE]

        for cf in source_files:
            fpath = root_dir / cf.path
            try:
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            lines = content.splitlines()
            for line_idx, line in enumerate(lines, start=1):
                # Skip comment lines
                stripped = line.strip()
                if stripped.startswith("#") or stripped.startswith("//") or stripped.startswith("*"):
                    continue

                for pattern, provider, description in URL_PATTERNS:
                    if pattern.search(line):
                        func_name = _find_enclosing_function(lines, line_idx)
                        snippet_lines = lines[max(0, line_idx - 1): min(len(lines), line_idx + 2)]
                        evidence = "\n".join(snippet_lines).strip()

                        detections.append(Detection(
                            file_path=cf.path,
                            line_number=line_idx,
                            function_name=func_name,
                            evidence=evidence,
                            detection_type=DetectionType.URL_HTTP,
                            provider=provider,
                            confidence=Confidence.HIGH,
                            layer=self.layer_number,
                        ))
                        break

        return detections
