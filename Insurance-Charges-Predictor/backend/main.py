from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import joblib
import numpy as np
import json
import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, "model", "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")
META_PATH   = os.path.join(BASE_DIR, "model", "meta.json")

# ── Load artefacts ───────────────────────────────────────────────────────────
model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
with open(META_PATH) as f:
    meta = json.load(f)

# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Insurance Charges Predictor",
    description="Linear Regression model that predicts annual medical insurance charges.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ──────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    age: int        = Field(..., ge=18, le=100, description="Age of the person (18–100)")
    is_female: int  = Field(..., ge=0, le=1,   description="1 = Female, 0 = Male")
    bmi: float      = Field(..., ge=10, le=60,  description="Body Mass Index")
    children: int   = Field(..., ge=0, le=10,  description="Number of dependent children")
    is_smoker: int  = Field(..., ge=0, le=1,   description="1 = Smoker, 0 = Non-smoker")
    region_southeast: int = Field(..., ge=0, le=1, description="1 = Southeast region")

    @field_validator("bmi")
    @classmethod
    def round_bmi(cls, v):
        return round(v, 2)


class PredictResponse(BaseModel):
    predicted_charges: float
    risk_level: str
    model_r2: float
    input_summary: dict


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    r2_score: float
    features: list


# ── Helpers ──────────────────────────────────────────────────────────────────
def get_risk_level(charge: float) -> str:
    if charge < 8000:
        return "Low"
    elif charge < 20000:
        return "Medium"
    elif charge < 40000:
        return "High"
    else:
        return "Very High"


def preprocess(req: PredictRequest) -> np.ndarray:
    """Apply the same preprocessing as training."""
    bmi_obese = 1 if req.bmi >= 30 else 0

    # Scale age, bmi, children  (order must match training: age, bmi, children)
    scaled = scaler.transform([[req.age, req.bmi, req.children]])[0]
    age_s, bmi_s, children_s = scaled

    # Feature order: age, is_female, bmi, children, is_smoker, region_southeast, bmi_category_Obese
    row = np.array([[age_s, req.is_female, bmi_s, children_s,
                     req.is_smoker, req.region_southeast, bmi_obese]])
    return row


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"])
def root():
    return {"message": "Insurance Charges Prediction API is running 🚀"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    return HealthResponse(
        status="ok",
        model_loaded=True,
        r2_score=meta["r2_score"],
        features=meta["features"],
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(req: PredictRequest):
    try:
        X = preprocess(req)
        charge = float(model.predict(X)[0])
        charge = max(charge, 0)          # no negative charges
        charge = round(charge, 2)

        return PredictResponse(
            predicted_charges=charge,
            risk_level=get_risk_level(charge),
            model_r2=meta["r2_score"],
            input_summary=req.model_dump(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info", tags=["Model"])
def model_info():
    return {
        "algorithm": "Linear Regression",
        "features": meta["features"],
        "scaled_columns": meta["scaled_cols"],
        "r2_score": meta["r2_score"],
        "target": "charges (annual medical insurance cost in USD)",
    }
