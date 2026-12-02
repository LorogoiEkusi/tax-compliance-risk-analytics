
from pathlib import Path
from datetime import datetime
import math
import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

# Load the saved model artifact
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "isolation_forest_tax_risk.joblib"

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
scaler = artifact["scaler"]
feature_names = artifact["feature_names"]

app = FastAPI(
    title="Tax Compliance Risk Analytics API",
    description=(
        "Academic anomaly detection prototype using UCI Online Retail II. "
        "Flags unusual transaction patterns for human review only."
    ),
    version="1.0.0"
)


class TransactionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Quantity: float
    Price: float
    InvoiceLineCount: int = Field(ge=1)
    InvoiceTotalQuantity: float
    InvoiceTotalValue: float
    InvoiceDate: datetime


def signed_log(value: float) -> float:
    return float(np.sign(value) * np.log1p(abs(value)))


def build_features(data: TransactionInput) -> pd.DataFrame:

    date = data.InvoiceDate

    hour = date.hour
    day_of_week = date.weekday()
    month = date.month
    day_of_month = date.day

    line_value = data.Quantity * data.Price

    features = {
        "Quantity": signed_log(data.Quantity),
        "Price": signed_log(data.Price),
        "Line_Value": signed_log(line_value),
        "IsWeekend": int(day_of_week >= 5),
        "InvoiceLineCount": data.InvoiceLineCount,
        "InvoiceTotalQuantity": signed_log(
            data.InvoiceTotalQuantity
        ),
        "InvoiceTotalValue": signed_log(
            data.InvoiceTotalValue
        ),
        "Hour_sin": math.sin(2 * math.pi * hour / 24),
        "Hour_cos": math.cos(2 * math.pi * hour / 24),
        "DayOfWeek_sin": math.sin(
            2 * math.pi * day_of_week / 7
        ),
        "DayOfWeek_cos": math.cos(
            2 * math.pi * day_of_week / 7
        ),
        "Month_sin": math.sin(
            2 * math.pi * (month - 1) / 12
        ),
        "Month_cos": math.cos(
            2 * math.pi * (month - 1) / 12
        ),
        "DayOfMonth_sin": math.sin(
            2 * math.pi * (day_of_month - 1) / 31
        ),
        "DayOfMonth_cos": math.cos(
            2 * math.pi * (day_of_month - 1) / 31
        )
    }

    return pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )


@app.get("/")
def home():
    return {
        "message": "Tax Compliance Risk Analytics API",
        "status": "running",
        "model": artifact["model_name"],
        "purpose": "Unusual transaction pattern detection"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "feature_count": len(feature_names)
    }


@app.post("/predict")
def predict(data: TransactionInput):

    try:
        features = build_features(data)

        if not np.isfinite(features.to_numpy()).all():
            raise HTTPException(
                status_code=422,
                detail="Input produced invalid numerical features."
            )

        scaled_features = scaler.transform(features)

        prediction = int(model.predict(scaled_features)[0])
        anomaly_score = float(model.score_samples(scaled_features)[0])
        decision_score = float(model.decision_function(scaled_features)[0])

        return {
            "prediction": prediction,
            "review_flag": prediction == -1,
            "classification": (
                "Unusual pattern - review recommended"
                if prediction == -1
                else "No anomaly detected"
            ),
            "anomaly_score": anomaly_score,
            "decision_score": decision_score,
            "model": artifact["model_name"],
            "notice": (
                "An anomaly flag is not evidence of fraud, tax evasion "
                "or non-compliance. Human verification is required."
            )
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}"
        )
