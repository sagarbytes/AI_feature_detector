"""
Layer 6 — Model Loading & Inference Pattern Scanner (Bonus Layer)

Detects local model loading, GGUF/GGML file usage, model weight loading,
pipeline creation, and other patterns indicating local AI model inference.

This layer catches cases where AI is used without any external API.

Confidence: HIGH for model loading, MEDIUM for inference patterns
"""

from __future__ import annotations

import re
from pathlib import Path

from scanner.layers.base import BaseLayer
from scanner.layers.urls import _find_enclosing_function
from scanner.models import ClassifiedFile, Confidence, Detection, DetectionType, FileBucket

# ── Model loading patterns ───────────────────────────────────────────────────

MODEL_LOADING_PATTERNS: list[tuple[re.Pattern, str, str, Confidence]] = [
    # HuggingFace model loading
    (re.compile(r'\.from_pretrained\s*\('), "HuggingFace", "Loading pretrained model", Confidence.HIGH),
    (re.compile(r'AutoModelFor\w+\s*\.'), "HuggingFace", "AutoModel class usage", Confidence.HIGH),
    (re.compile(r'AutoTokenizer\s*\.'), "HuggingFace", "AutoTokenizer usage", Confidence.HIGH),
    (re.compile(r'pipeline\s*\(\s*["\'](?:text-generation|sentiment|summarization|translation|fill-mask|question-answering|zero-shot|text2text|feature-extraction|text-classification|token-classification|ner|conversational)'), "HuggingFace", "HuggingFace pipeline", Confidence.HIGH),

    # GGUF / GGML / llama.cpp
    (re.compile(r'\.gguf\b', re.IGNORECASE), "llama.cpp", "GGUF model file reference", Confidence.HIGH),
    (re.compile(r'\.ggml\b', re.IGNORECASE), "llama.cpp", "GGML model file reference", Confidence.HIGH),
    (re.compile(r'\bLlama\s*\(\s*model_path'), "llama.cpp", "Llama model loading", Confidence.HIGH),
    (re.compile(r'\bLlamaCpp\s*\('), "llama.cpp", "LlamaCpp instantiation", Confidence.HIGH),

    # PyTorch model loading
    (re.compile(r'torch\.load\s*\('), "PyTorch", "PyTorch model loading", Confidence.MEDIUM),
    (re.compile(r'torch\.jit\.load\s*\('), "PyTorch", "PyTorch JIT model loading", Confidence.MEDIUM),
    (re.compile(r'\.load_state_dict\s*\('), "PyTorch", "Loading model state dict", Confidence.MEDIUM),

    # TensorFlow / Keras model loading
    (re.compile(r'tf\.saved_model\.load\s*\('), "TensorFlow", "TensorFlow SavedModel loading", Confidence.MEDIUM),
    (re.compile(r'tf\.keras\.models\.load_model\s*\('), "TensorFlow", "Keras model loading", Confidence.MEDIUM),
    (re.compile(r'keras\.models\.load_model\s*\('), "TensorFlow/Keras", "Keras model loading", Confidence.MEDIUM),

    # ONNX Runtime
    (re.compile(r'onnxruntime\.InferenceSession\s*\('), "ONNX Runtime", "ONNX inference session", Confidence.HIGH),
    (re.compile(r'ort\.InferenceSession\s*\('), "ONNX Runtime", "ONNX inference session", Confidence.HIGH),

    # vLLM
    (re.compile(r'LLM\s*\(\s*model\s*='), "vLLM", "vLLM model loading", Confidence.HIGH),
    (re.compile(r'SamplingParams\s*\('), "vLLM", "vLLM sampling params", Confidence.HIGH),

    # ctransformers
    (re.compile(r'CTransformers\s*\('), "CTransformers", "CTransformers model loading", Confidence.HIGH),
    (re.compile(r'AutoModelForCausalLM\s*\.\s*from_pretrained'), "HuggingFace", "Causal LM loading", Confidence.HIGH),
    (re.compile(r'AutoModelForSeq2SeqLM\s*\.\s*from_pretrained'), "HuggingFace", "Seq2Seq LM loading", Confidence.HIGH),

    # Sentence Transformers
    (re.compile(r'SentenceTransformer\s*\('), "HuggingFace", "Sentence Transformer model loading", Confidence.HIGH),

    # Stable Diffusion / image generation
    (re.compile(r'StableDiffusionPipeline\s*\.'), "HuggingFace", "Stable Diffusion pipeline", Confidence.HIGH),
    (re.compile(r'DiffusionPipeline\s*\.'), "HuggingFace", "Diffusion pipeline", Confidence.HIGH),

    # MLX (Apple Silicon)
    (re.compile(r'\bmlx\.core\b'), "Apple/MLX", "MLX framework usage", Confidence.HIGH),
    (re.compile(r'\bmlx_lm\b'), "Apple/MLX", "MLX language model", Confidence.HIGH),

    # Model file patterns
    (re.compile(r'\.safetensors\b'), "HuggingFace", "SafeTensors model file", Confidence.HIGH),
    (re.compile(r'\.pt\b.*model'), "PyTorch", "PyTorch model file", Confidence.MEDIUM),
    (re.compile(r'\.h5\b.*model'), "TensorFlow/Keras", "Keras model file", Confidence.MEDIUM),
    (re.compile(r'\.tflite\b'), "TensorFlow", "TFLite model file", Confidence.MEDIUM),
    (re.compile(r'\.onnx\b'), "ONNX", "ONNX model file", Confidence.MEDIUM),
]


class ModelLoadingLayer(BaseLayer):
    layer_number = 6
    layer_name = "model_loading"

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
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or stripped.startswith("//"):
                    continue

                for pattern, provider, description, confidence in MODEL_LOADING_PATTERNS:
                    if pattern.search(line):
                        func_name = _find_enclosing_function(lines, line_idx)
                        snippet_lines = lines[max(0, line_idx - 1): min(len(lines), line_idx + 2)]
                        evidence = "\n".join(snippet_lines).strip()

                        detections.append(Detection(
                            file_path=cf.path,
                            line_number=line_idx,
                            function_name=func_name,
                            evidence=evidence,
                            detection_type=DetectionType.MODEL_LOADING,
                            provider=provider,
                            confidence=confidence,
                            layer=self.layer_number,
                        ))
                        break

        return detections
