"""
AI Feature Detector — FastAPI Application Entry Point

A 6-layer cascade scanner that detects AI/LLM usage in any codebase.

Usage:
  # Start the API server
  python app.py

  # Or use the CLI directly
  python cli.py /path/to/codebase
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router as scan_router

app = FastAPI(
    title="AI Feature Detector",
    description=(
        "Analyzes source code to detect AI/LLM capabilities. "
        "Uses a 6-layer cascade scanner covering dependencies, imports, "
        "config files, URLs, behavioral patterns, and model loading."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — permissive for local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ───────────────────────────────────────────────────────────────────

app.include_router(scan_router)


@app.get("/", tags=["system"])
async def root():
    """Root endpoint with helpful links."""
    return {
        "message": "Welcome to the AI Feature Detector API",
        "documentation": "/docs",
        "health_check": "/health",
        "usage": "Use the /scan endpoints to analyze codebases."
    }


@app.get("/health", tags=["system"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "ai-feature-detector", "version": "1.0.0"}


# ── Dev server ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8888, reload=True)
