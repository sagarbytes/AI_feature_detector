# 🔍 AI Feature Detector

A 6-layer cascade scanner that analyzes source code to detect AI/LLM capabilities in any codebase.

Built with **Python** and **FastAPI**.

---

## Features

- **6-Layer Detection Cascade** — Dependencies → Imports → Config → URLs → Behavioral → Model Loading
- **LLM Audit Layer (Layer 7)** — Uses local Ollama (Llama 3) to analyze findings and provide semantic reasoning.
- **Multi-Language Support** — Python, JavaScript/TypeScript, Go, Rust, Java, Kotlin, Ruby, PHP, and more
- **100+ AI Libraries** — OpenAI, Anthropic, Google, LangChain, LlamaIndex, HuggingFace, Ollama, Cohere, etc.
- **Rich Terminal Output** — Beautiful CLI with color-coded verdicts, tables, and evidence snippets
- **FastAPI REST API** — Scan local directories, upload ZIPs, or clone GitHub repos
- **JSON Export** — Machine-readable output for CI/CD integration

---

## Quick Start

### 1. Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. CLI Usage (Terminal)

```bash
# Interactive prompt (recommended)
python cli.py

# Scan a local directory
python cli.py /path/to/your/codebase

# Scan a GitHub repo
python cli.py https://github.com/user/repo

# Output as JSON
python cli.py /path/to/codebase --json

# Verbose mode (show file classification)
clearpython cli.py /path/to/codebase --verbose

# Save JSON report to file
python cli.py /path/to/codebase --json --output report.json
```

### 3. API Usage (FastAPI)

```bash
# Start the server
python app.py
```

The API runs at `http://localhost:8888`. Swagger docs at `/docs`.

#### Endpoints

| Method | Endpoint        | Description                    |
|--------|-----------------|--------------------------------|
| POST   | `/scan/local`   | Scan a local directory path    |
| POST   | `/scan/upload`  | Upload a ZIP and scan          |
| POST   | `/scan/github`  | Clone a GitHub repo and scan   |
| GET    | `/health`       | Health check                   |

---

## Detection Layers

| Layer | Name             | Scans                          | Confidence |
|-------|------------------|--------------------------------|------------|
| 1     | Dependencies     | go.mod, package.json, etc.     | HIGH       |
| 2     | Import Statements| Top of source files            | HIGH       |
| 3     | Config Files     | .env, config.yaml, Dockerfile  | MEDIUM     |
| 4     | URL & HTTP Calls | Full source files              | HIGH       |
| 5     | Behavioral       | Parameters, chat structures    | MEDIUM     |
| 6     | Model Loading    | from_pretrained, GGUF, etc.    | HIGH       |
| 7     | LLM Audit        | Semantic verification via Ollama| HIGH       |

---

## Output Format

### Verdict
```
AI DETECTED: YES
Confidence: HIGH
Score: 0.70
Detections: 28
```

### Detection Details
Each detection includes:
- File path and line number
- Enclosing function name
- Evidence snippet (1-3 lines)
- Detection type and provider
- Confidence level
- **🤖 LLM Analysis** (if audited by Layer 7)

### Feature Summary
Plain-English explanations of each AI feature found.

---

## Supported Providers (80+)

OpenAI, Anthropic, Google (Gemini/Vertex), Cohere, LangChain, LlamaIndex, Ollama, HuggingFace, Pinecone, ChromaDB, Weaviate, Qdrant, Milvus, FAISS, PyTorch, TensorFlow, Keras, scikit-learn, Replicate, Mistral, Groq, Together AI, Fireworks AI, vLLM, Azure AI, AWS Bedrock, Stability AI, DeepSeek, Perplexity, MLflow, CrewAI, AutoGen, ONNX Runtime, Apple MLX, llama.cpp, and more.

---

## License

MIT
