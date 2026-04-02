"""
Clinical Trials RAG — FastAPI REST API
Run: uvicorn src.api:app --reload
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import time
import logging

from src.rag_pipeline import ClinicalTrialsRAG

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────

app = FastAPI(
    title="Clinical Trials RAG API",
    description="RAG-powered Q&A system for clinical trials data",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline: Optional[ClinicalTrialsRAG] = None


# ─────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 4

    class Config:
        json_schema_extra = {
            "example": {
                "question": "What were the primary endpoints in NCT001234?",
                "top_k": 4,
            }
        }


class SourceDocument(BaseModel):
    content: str
    source: str
    trial_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    latency_ms: float
    top_k_used: int


class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool
    version: str


# ─────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Initialize the RAG pipeline on startup."""
    global pipeline
    logger.info("Initializing RAG pipeline...")
    try:
        pipeline = ClinicalTrialsRAG(use_sample_data=True)
        pipeline.ingest()
        logger.info("Pipeline ready!")
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        # Don't crash the app — health endpoint will report not ready


# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Check if the API and pipeline are ready."""
    return HealthResponse(
        status="ok",
        pipeline_ready=pipeline is not None and pipeline.qa_chain is not None,
        version="1.0.0",
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Query the RAG pipeline with a clinical trials question.
    
    Example questions:
    - "What was the primary endpoint of the diabetes trial?"
    - "What were the adverse events in NCT001234?"
    - "How do MACE endpoints work in cardiovascular trials?"
    - "What was the overall response rate in the lung cancer study?"
    """
    if not pipeline or not pipeline.qa_chain:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not ready. Try again in a moment.",
        )

    start = time.time()

    try:
        result = pipeline.query(request.question)
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = (time.time() - start) * 1000

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        latency_ms=round(latency_ms, 2),
        top_k_used=request.top_k,
    )


@app.post("/ingest")
def trigger_ingestion(force_reload: bool = False):
    """
    Trigger document re-ingestion.
    Set force_reload=True to rebuild the vector store from scratch.
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    try:
        pipeline.ingest(force_reload=force_reload)
        return {"status": "success", "message": "Ingestion complete"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sample-questions")
def get_sample_questions():
    """Return example questions to try with the demo data."""
    return {
        "sample_questions": [
            "What was the primary endpoint of the diabetes trial?",
            "What were the eligibility criteria for NCT001234?",
            "How did Drug X compare to placebo in HbA1c reduction?",
            "What were the adverse events in the lung cancer study?",
            "What is a MACE endpoint and when is it used?",
            "What was the overall response rate in Arm A of the NSCLC trial?",
            "What statistical methods are recommended for CV outcome trials?",
            "What was the sample size in the diabetes trial?",
        ]
    }
