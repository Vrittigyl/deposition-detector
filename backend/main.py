"""FastAPI entrypoint. Serves the desk and the two analysis routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .extractor import ExtractionError, extract_claim_pairs
from .rules import evaluate_pairs

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "static" / "index.html"
load_dotenv(ROOT / ".env")

app = FastAPI(title="Deposition Contradiction Detector")


class AnalyzeRequest(BaseModel):
    transcript_1: str
    transcript_2: str
    tolerance_mins: int = Field(default=30, ge=0, le=60)


class RecalculateRequest(BaseModel):
    raw_pairs: List[Dict[str, Any]]
    tolerance_mins: int = Field(default=30, ge=0, le=60)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX, headers={"Cache-Control": "no-cache"})


@app.post("/api/analyze")
def analyze(body: AnalyzeRequest) -> dict:
    try:
        pairs, source = extract_claim_pairs(body.transcript_1, body.transcript_2)
    except ExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    result = evaluate_pairs(pairs, body.tolerance_mins)
    result["source"] = source
    return result


@app.post("/api/recalculate")
def recalculate(body: RecalculateRequest) -> dict:
    return evaluate_pairs(body.raw_pairs, body.tolerance_mins)
