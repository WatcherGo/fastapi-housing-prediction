import io
import logging
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, FiniteFloat

BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

model = joblib.load(BASE_DIR / "housing_model.joblib")
columns = joblib.load(BASE_DIR / "model_columns.joblib")
FEATURE_COLUMNS = list(columns)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="California Housing Price Prediction API",
    description="An educational machine-learning demo using the California housing dataset.",
    version="1.0.0",
)


class HouseFeatures(BaseModel):
    MedInc: FiniteFloat = Field(gt=0, description="Median income of the neighborhood")
    HouseAge: FiniteFloat = Field(gt=0, description="Age of the house in years")
    AveRooms: FiniteFloat = Field(gt=0, description="Average number of rooms per household")
    AveBedrms: FiniteFloat = Field(gt=0, description="Average number of bedrooms per household")
    Population: FiniteFloat = Field(gt=0, description="Population of the neighborhood")
    AveOccup: FiniteFloat = Field(gt=0, description="Average number of occupants per household")
    Latitude: FiniteFloat = Field(ge=-90, le=90, description="Latitude of the location")
    Longitude: FiniteFloat = Field(ge=-180, le=180, description="Longitude of the location")


def _validate_csv(contents: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid CSV.") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="The uploaded CSV file has no data rows.")

    missing_columns = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {', '.join(missing_columns)}",
        )

    feature_data = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if feature_data.isna().any().any():
        raise HTTPException(
            status_code=400,
            detail="All feature values must be valid finite numbers.",
        )
    if feature_data.isin([float("inf"), float("-inf")]).any().any():
        raise HTTPException(
            status_code=400,
            detail="All feature values must be valid finite numbers.",
        )

    positive_columns = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
    ]
    if (feature_data[positive_columns] <= 0).any().any():
        raise HTTPException(
            status_code=400,
            detail="Income, age, room, population, and occupancy values must be greater than zero.",
        )

    if not feature_data["Latitude"].between(-90, 90).all():
        raise HTTPException(status_code=400, detail="Latitude values must be between -90 and 90.")
    if not feature_data["Longitude"].between(-180, 180).all():
        raise HTTPException(status_code=400, detail="Longitude values must be between -180 and 180.")

    df[FEATURE_COLUMNS] = feature_data
    return df


@app.get("/")
def home():
    return {
        "message": "California Housing Price Prediction API",
        "status": "success",
        "endpoint": "/predict",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"message": "API is healthy", "status": "success"}


@app.post("/predict")
def predict(features: HouseFeatures):
    try:
        input_data = pd.DataFrame([features.model_dump()], columns=FEATURE_COLUMNS)
        price_usd = round(float(model.predict(input_data)[0]) * 100_000, 2)
    except Exception as exc:
        logger.exception("Model prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc

    return {
        "price_usd": price_usd,
        "price": f"${price_usd:,.2f}",
        "message": "Prediction successful",
        "status": "success",
    }


@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):
    if Path(file.filename or "").suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")

    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"CSV file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB upload limit.",
        )

    df = _validate_csv(contents)
    try:
        prices_usd = (model.predict(df[FEATURE_COLUMNS]) * 100_000).round(2)
    except Exception as exc:
        logger.exception("Batch model prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc

    df["predicted_price_usd"] = prices_usd
    output = df.to_csv(index=False)
    return StreamingResponse(
        io.StringIO(output),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"},
    )
