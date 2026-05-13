"""
Layer 1 — Dependency File Scanner

Scans dependency manifests (go.mod, package.json, requirements.txt, Cargo.toml,
pom.xml, Gemfile, etc.) for known AI/ML library names.

Confidence: HIGH
"""

from __future__ import annotations

import re
from pathlib import Path

from scanner.layers.base import BaseLayer
from scanner.models import ClassifiedFile, Confidence, Detection, DetectionType, FileBucket

# ── Known AI / ML dependencies mapped to their provider ──────────────────────

AI_DEPENDENCIES: dict[str, str] = {
    # OpenAI
    "openai": "OpenAI",
    "tiktoken": "OpenAI",
    # Anthropic
    "anthropic": "Anthropic",
    "@anthropic-ai/sdk": "Anthropic",
    # Google
    "google-generativeai": "Google",
    "google-cloud-aiplatform": "Google",
    "@google/generative-ai": "Google",
    "vertexai": "Google",
    "google-ai-generativelanguage": "Google",
    # Cohere
    "cohere": "Cohere",
    "cohere-ai": "Cohere",
    # LangChain
    "langchain": "LangChain",
    "langchain-core": "LangChain",
    "langchain-openai": "LangChain/OpenAI",
    "langchain-anthropic": "LangChain/Anthropic",
    "langchain-community": "LangChain",
    "langchain-google-genai": "LangChain/Google",
    "langchain-google-vertexai": "LangChain/Google",
    "langsmith": "LangChain",
    "@langchain/core": "LangChain",
    "@langchain/openai": "LangChain/OpenAI",
    "@langchain/anthropic": "LangChain/Anthropic",
    # LlamaIndex
    "llama-index": "LlamaIndex",
    "llama-index-core": "LlamaIndex",
    "llama-index-llms-openai": "LlamaIndex/OpenAI",
    "llamaindex": "LlamaIndex",
    # Ollama
    "ollama": "Ollama",
    "ollama-ai-provider": "Ollama",
    "ollama_rs": "Ollama",
    # HuggingFace
    "transformers": "HuggingFace",
    "huggingface-hub": "HuggingFace",
    "huggingface_hub": "HuggingFace",
    "datasets": "HuggingFace",
    "tokenizers": "HuggingFace",
    "accelerate": "HuggingFace",
    "diffusers": "HuggingFace",
    "sentence-transformers": "HuggingFace",
    "setfit": "HuggingFace",
    "@huggingface/inference": "HuggingFace",
    # Vector DBs
    "chromadb": "ChromaDB",
    "pinecone-client": "Pinecone",
    "pinecone": "Pinecone",
    "@pinecone-database/pinecone": "Pinecone",
    "weaviate-client": "Weaviate",
    "qdrant-client": "Qdrant",
    "milvus": "Milvus",
    "pymilvus": "Milvus",
    "faiss-cpu": "Meta/FAISS",
    "faiss-gpu": "Meta/FAISS",
    # Embedding / ML
    "sentence-transformers": "HuggingFace",
    "openai-whisper": "OpenAI",
    "whisper": "OpenAI",
    # Vercel AI SDK
    "ai": "Vercel AI SDK",
    "@ai-sdk/openai": "Vercel AI SDK/OpenAI",
    "@ai-sdk/anthropic": "Vercel AI SDK/Anthropic",
    "@ai-sdk/google": "Vercel AI SDK/Google",
    # AWS
    "boto3": "AWS",  # flagged only if bedrock usage found later
    "amazon-bedrock-runtime": "AWS Bedrock",
    # Azure
    "azure-ai-inference": "Azure AI",
    "azure-cognitiveservices-speech": "Azure AI",
    # Replicate
    "replicate": "Replicate",
    # Mistral
    "mistralai": "Mistral",
    # Groq
    "groq": "Groq",
    # Together
    "together": "Together AI",
    # Fireworks
    "fireworks-ai": "Fireworks AI",
    # vLLM
    "vllm": "vLLM",
    # MLflow / experiment tracking
    "mlflow": "MLflow",
    # PyTorch / TensorFlow (ML frameworks — lower signal)
    "torch": "PyTorch",
    "torchvision": "PyTorch",
    "torchaudio": "PyTorch",
    "tensorflow": "TensorFlow",
    "tensorflow-gpu": "TensorFlow",
    "keras": "TensorFlow/Keras",
    "jax": "Google/JAX",
    "flax": "Google/JAX",
    # ONNX
    "onnxruntime": "ONNX Runtime",
    "onnx": "ONNX",
    # scikit-learn (ML, not LLM — lower signal but still relevant)
    "scikit-learn": "scikit-learn",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    # Stability AI
    "stability-sdk": "Stability AI",
    # CrewAI
    "crewai": "CrewAI",
    # AutoGen
    "pyautogen": "Microsoft/AutoGen",
    "autogen": "Microsoft/AutoGen",
}

# Some deps like "boto3" are too generic on their own.
# We only flag them if paired with other AI signals.
GENERIC_DEPS: set[str] = {"boto3"}


class DependencyLayer(BaseLayer):
    layer_number = 1
    layer_name = "dependency_files"

    def scan(self, root_dir: Path, files: list[ClassifiedFile]) -> list[Detection]:
        detections: list[Detection] = []
        dep_files = [f for f in files if f.bucket == FileBucket.DEPENDENCY]

        for cf in dep_files:
            fpath = root_dir / cf.path
            try:
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            lines = content.splitlines()
            for line_idx, line in enumerate(lines, start=1):
                line_lower = line.lower().strip()
                if not line_lower or line_lower.startswith("#") or line_lower.startswith("//"):
                    continue

                for dep_name, provider in AI_DEPENDENCIES.items():
                    if dep_name in GENERIC_DEPS:
                        continue  # skip generic ones at L1

                    # Match the dependency name as a word boundary
                    # Handles: "openai>=1.0", '"openai": "^4.0"', 'require openai'
                    pattern = re.compile(
                        r'(?:^|[\s"\':,/])' + re.escape(dep_name) + r'(?:[\s"\':,/=><\[\]@;]|$)',
                        re.IGNORECASE,
                    )
                    if pattern.search(line):
                        # Grab up to 3 lines for context
                        snippet_lines = lines[max(0, line_idx - 1): min(len(lines), line_idx + 2)]
                        evidence = "\n".join(snippet_lines).strip()

                        detections.append(Detection(
                            file_path=cf.path,
                            line_number=line_idx,
                            function_name=None,
                            evidence=evidence,
                            detection_type=DetectionType.DEPENDENCY,
                            provider=provider,
                            confidence=Confidence.HIGH,
                            layer=self.layer_number,
                        ))
                        break  # one detection per line is enough

        return detections
