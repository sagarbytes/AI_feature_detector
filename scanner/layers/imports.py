"""
Layer 2 — Import Statement Scanner

Scans the top portion of source files for import / require / use statements
that reference known AI/ML libraries.

Confidence: HIGH
"""

from __future__ import annotations

import re
from pathlib import Path

from scanner.layers.base import BaseLayer
from scanner.models import ClassifiedFile, Confidence, Detection, DetectionType, FileBucket

# ── Import patterns per language ─────────────────────────────────────────────

# Map: regex pattern → (provider, description)
# These are applied line-by-line against the top of source files.

IMPORT_PATTERNS: list[tuple[re.Pattern, str, str]] = [
    # ── Python ────────────────────────────────────────────────────────────
    (re.compile(r'^\s*(?:from|import)\s+openai\b'), "OpenAI", "OpenAI SDK import"),
    (re.compile(r'^\s*(?:from|import)\s+anthropic\b'), "Anthropic", "Anthropic SDK import"),
    (re.compile(r'^\s*(?:from|import)\s+google\.generativeai\b'), "Google", "Google Generative AI import"),
    (re.compile(r'^\s*(?:from|import)\s+vertexai\b'), "Google", "Vertex AI import"),
    (re.compile(r'^\s*(?:from|import)\s+cohere\b'), "Cohere", "Cohere SDK import"),
    (re.compile(r'^\s*(?:from|import)\s+langchain'), "LangChain", "LangChain import"),
    (re.compile(r'^\s*(?:from|import)\s+llama_index'), "LlamaIndex", "LlamaIndex import"),
    (re.compile(r'^\s*(?:from|import)\s+llamaindex'), "LlamaIndex", "LlamaIndex import"),
    (re.compile(r'^\s*(?:from|import)\s+ollama\b'), "Ollama", "Ollama SDK import"),
    (re.compile(r'^\s*(?:from|import)\s+transformers\b'), "HuggingFace", "HuggingFace Transformers import"),
    (re.compile(r'^\s*(?:from|import)\s+huggingface_hub\b'), "HuggingFace", "HuggingFace Hub import"),
    (re.compile(r'^\s*(?:from|import)\s+diffusers\b'), "HuggingFace", "HuggingFace Diffusers import"),
    (re.compile(r'^\s*(?:from|import)\s+sentence_transformers\b'), "HuggingFace", "Sentence Transformers import"),
    (re.compile(r'^\s*(?:from|import)\s+chromadb\b'), "ChromaDB", "ChromaDB import"),
    (re.compile(r'^\s*(?:from|import)\s+pinecone\b'), "Pinecone", "Pinecone import"),
    (re.compile(r'^\s*(?:from|import)\s+weaviate\b'), "Weaviate", "Weaviate import"),
    (re.compile(r'^\s*(?:from|import)\s+qdrant_client\b'), "Qdrant", "Qdrant import"),
    (re.compile(r'^\s*(?:from|import)\s+pymilvus\b'), "Milvus", "Milvus import"),
    (re.compile(r'^\s*(?:from|import)\s+faiss\b'), "Meta/FAISS", "FAISS import"),
    (re.compile(r'^\s*(?:from|import)\s+torch\b'), "PyTorch", "PyTorch import"),
    (re.compile(r'^\s*(?:from|import)\s+tensorflow\b'), "TensorFlow", "TensorFlow import"),
    (re.compile(r'^\s*(?:from|import)\s+keras\b'), "TensorFlow/Keras", "Keras import"),
    (re.compile(r'^\s*(?:from|import)\s+sklearn\b'), "scikit-learn", "scikit-learn import"),
    (re.compile(r'^\s*(?:from|import)\s+xgboost\b'), "XGBoost", "XGBoost import"),
    (re.compile(r'^\s*(?:from|import)\s+lightgbm\b'), "LightGBM", "LightGBM import"),
    (re.compile(r'^\s*(?:from|import)\s+replicate\b'), "Replicate", "Replicate import"),
    (re.compile(r'^\s*(?:from|import)\s+mistralai\b'), "Mistral", "Mistral import"),
    (re.compile(r'^\s*(?:from|import)\s+groq\b'), "Groq", "Groq SDK import"),
    (re.compile(r'^\s*(?:from|import)\s+together\b'), "Together AI", "Together AI import"),
    (re.compile(r'^\s*(?:from|import)\s+fireworks\b'), "Fireworks AI", "Fireworks AI import"),
    (re.compile(r'^\s*(?:from|import)\s+vllm\b'), "vLLM", "vLLM import"),
    (re.compile(r'^\s*(?:from|import)\s+mlflow\b'), "MLflow", "MLflow import"),
    (re.compile(r'^\s*(?:from|import)\s+crewai\b'), "CrewAI", "CrewAI import"),
    (re.compile(r'^\s*(?:from|import)\s+autogen\b'), "Microsoft/AutoGen", "AutoGen import"),
    (re.compile(r'^\s*(?:from|import)\s+tiktoken\b'), "OpenAI", "Tiktoken tokenizer import"),
    (re.compile(r'^\s*(?:from|import)\s+onnxruntime\b'), "ONNX Runtime", "ONNX Runtime import"),
    (re.compile(r'^\s*(?:from|import)\s+stability_sdk\b'), "Stability AI", "Stability AI import"),
    (re.compile(r'^\s*(?:from|import)\s+azure\.ai\b'), "Azure AI", "Azure AI import"),

    # ── JavaScript / TypeScript ───────────────────────────────────────────
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]openai['"]"""), "OpenAI", "OpenAI JS SDK import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]@anthropic-ai/sdk['"]"""), "Anthropic", "Anthropic JS SDK import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]@google/generative-ai['"]"""), "Google", "Google Generative AI JS import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]cohere-ai['"]"""), "Cohere", "Cohere JS SDK import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]@langchain/"""), "LangChain", "LangChain JS import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]langchain"""), "LangChain", "LangChain JS import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]llamaindex['"]"""), "LlamaIndex", "LlamaIndex JS import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]ollama['"]"""), "Ollama", "Ollama JS import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]replicate['"]"""), "Replicate", "Replicate JS import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]@huggingface/inference['"]"""), "HuggingFace", "HuggingFace JS import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]@pinecone-database/pinecone['"]"""), "Pinecone", "Pinecone JS import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]chromadb['"]"""), "ChromaDB", "ChromaDB JS import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]ai['"]"""), "Vercel AI SDK", "Vercel AI SDK import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]@ai-sdk/"""), "Vercel AI SDK", "Vercel AI SDK provider import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]groq-sdk['"]"""), "Groq", "Groq JS SDK import"),
    (re.compile(r"""(?:require|import)\s*\(?\s*['"]mistralai['"]"""), "Mistral", "Mistral JS SDK import"),

    # ── Go ────────────────────────────────────────────────────────────────
    (re.compile(r'^\s*"github\.com/sashabaranov/go-openai"'), "OpenAI", "Go OpenAI SDK import"),
    (re.compile(r'^\s*"github\.com/anthropics/anthropic-sdk-go"'), "Anthropic", "Go Anthropic SDK import"),
    (re.compile(r'^\s*"github\.com/tmc/langchaingo"'), "LangChain", "LangChainGo import"),
    (re.compile(r'^\s*"github\.com/ollama/ollama"'), "Ollama", "Go Ollama import"),

    # ── Rust ──────────────────────────────────────────────────────────────
    (re.compile(r'^\s*use\s+openai'), "OpenAI", "Rust OpenAI crate"),
    (re.compile(r'^\s*use\s+ollama_rs'), "Ollama", "Rust Ollama crate"),
    (re.compile(r'^\s*use\s+async_openai'), "OpenAI", "Rust async-openai crate"),

    # ── Java / Kotlin ────────────────────────────────────────────────────
    (re.compile(r'^\s*import\s+com\.theokanning\.openai'), "OpenAI", "Java OpenAI import"),
    (re.compile(r'^\s*import\s+dev\.langchain4j'), "LangChain", "LangChain4j import"),
    (re.compile(r'^\s*import\s+dev\.ai4j'), "LangChain", "LangChain4j import"),
]

# How many lines from the top of the file to scan for imports
MAX_IMPORT_LINES = 100


class ImportLayer(BaseLayer):
    layer_number = 2
    layer_name = "import_statements"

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
            scan_lines = lines[:MAX_IMPORT_LINES]

            for line_idx, line in enumerate(scan_lines, start=1):
                for pattern, provider, description in IMPORT_PATTERNS:
                    if pattern.search(line):
                        snippet_lines = lines[max(0, line_idx - 1): min(len(lines), line_idx + 2)]
                        evidence = "\n".join(snippet_lines).strip()

                        detections.append(Detection(
                            file_path=cf.path,
                            line_number=line_idx,
                            function_name=None,
                            evidence=evidence,
                            detection_type=DetectionType.IMPORT,
                            provider=provider,
                            confidence=Confidence.HIGH,
                            layer=self.layer_number,
                        ))
                        break  # one match per line

        return detections
