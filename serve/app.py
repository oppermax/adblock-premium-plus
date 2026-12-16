"""Prediction API for the two selected models.

    uvicorn serve.app:app --port 7860

POST /predict/{tracker|pdf}  {"instances": [{"<feature>": value, ...}, ...]}
Missing features are treated as NaN (the pipeline imputes them). The alert threshold chosen in Phase 4
is applied server-side, so clients get a ready-made decision.
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.intel_products import load_model, score, severity

DOMAINS = {"tracker": "domain1_tracker_radar", "pdf": "domain2_pdf_malware"}
MAX_INSTANCES = 1000
log = logging.getLogger("serve")
loaded: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    for key, domain_id in DOMAINS.items():
        loaded[key] = load_model(domain_id)  # verifies the SHA-256 before unpickling
    yield
    loaded.clear()


app = FastAPI(title="adblock-premium-plus", version=os.environ.get("MODEL_VERSION", "dev"), lifespan=lifespan)


class PredictRequest(BaseModel):
    instances: List[Dict[str, Any]] = Field(..., min_length=1, max_length=MAX_INSTANCES)


class Prediction(BaseModel):
    score: float
    is_threat: bool
    severity: str | None


class PredictResponse(BaseModel):
    domain_id: str
    model: str
    threshold: float
    model_sha256: str
    predictions: List[Prediction]


@app.get("/health")
def health():
    return {"status": "ok", "models": {k: m[1]["model"] for k, m in loaded.items()}}


@app.get("/models/{kind}")
def model_info(kind: str):
    if kind not in loaded:
        raise HTTPException(404, f"unknown model '{kind}', use one of {list(DOMAINS)}")
    meta = loaded[kind][1]
    keys = ["domain_id", "model", "threshold", "cost_fp", "cost_fn", "input_columns", "test_metrics", "model_sha256"]
    return {k: meta[k] for k in keys}


@app.post("/predict/{kind}", response_model=PredictResponse)
def predict(kind: str, req: PredictRequest):
    if kind not in loaded:
        raise HTTPException(404, f"unknown model '{kind}', use one of {list(DOMAINS)}")
    model, meta = loaded[kind]
    cols = meta["input_columns"]
    unknown = {k for row in req.instances for k in row} - set(cols)
    if unknown:
        raise HTTPException(422, f"unknown features: {sorted(unknown)[:10]}")
    try:
        X = pd.DataFrame(req.instances).reindex(columns=cols).apply(pd.to_numeric, errors="coerce")
        p = score(model, meta, X)
    except Exception as e:
        raise HTTPException(422, f"could not score input: {e}") from e
    preds = [
        Prediction(
            score=float(s), is_threat=bool(s >= meta["threshold"]), severity=severity(float(s), meta["threshold"])
        )
        for s in p
    ]
    # Scores only (no raw inputs): enough for the drift monitor, nothing sensitive logged.
    log.info(json.dumps({"kind": kind, "n": len(preds), "scores": [round(x.score, 4) for x in preds]}))
    return PredictResponse(
        domain_id=meta["domain_id"],
        model=meta["model"],
        threshold=meta["threshold"],
        model_sha256=meta["model_sha256"],
        predictions=preds,
    )
