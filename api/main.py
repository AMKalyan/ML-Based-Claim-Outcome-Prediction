from __future__ import annotations

from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import AppealGuidanceIn, AppealGuidanceOut, ClaimIn, PredictionOut
from src.appeal_guidance import retrieve_guidance
from src.config import CLASSES, MODEL_PATH, RAW_FEATURES

ml_state: dict[str, object] = {"pipeline": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup; unpickling per request would dominate the response time.
    if MODEL_PATH.exists():
        ml_state["pipeline"] = joblib.load(MODEL_PATH)
    else:
        ml_state["error"] = f"Model not found at {MODEL_PATH}. Run `python -m src.train` first."
    yield
    ml_state.clear()


app = FastAPI(
    title="Claim Outcome Prediction API",
    description="Predicts whether a claim will be Paid, Partially_Paid or Denied.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return 400 with the offending field, instead of FastAPI's default 422."""
    details = [
        {
            "field": ".".join(str(part) for part in err["loc"][1:]) or "body",
            "message": err["msg"],
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": "Invalid request payload.", "details": details},
    )


def get_pipeline():
    pipeline = ml_state.get("pipeline")
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(ml_state.get("error") or "Model is not loaded."),
        )
    return pipeline


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if ml_state.get("pipeline") is not None else "model_unavailable",
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict", response_model=PredictionOut)
def predict(claim: ClaimIn) -> PredictionOut:
    pipeline = get_pipeline()

    # The pipeline was fitted on a DataFrame, so it needs the same columns in the
    # same order as training.
    frame = pd.DataFrame([claim.model_dump()])[RAW_FEATURES]

    probabilities = pipeline.predict_proba(frame)[0]
    by_class = dict(zip(pipeline.classes_, probabilities))
    predicted = max(by_class, key=by_class.get)

    # classes_ is alphabetical; report in the order Paid, Partially_Paid, Denied.
    return PredictionOut(
        predicted_status=predicted,
        probabilities={cls: round(float(by_class[cls]), 4) for cls in CLASSES if cls in by_class},
    )


@app.post("/appeal-guidance", response_model=AppealGuidanceOut)
def appeal_guidance(payload: AppealGuidanceIn) -> AppealGuidanceOut:
    return AppealGuidanceOut(**retrieve_guidance(payload.denial_reason))
