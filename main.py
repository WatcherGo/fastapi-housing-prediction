import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
import io
from pydantic import BaseModel, Field

app = FastAPI()

model = joblib.load("housing_model.joblib")
columns = joblib.load("model_columns.joblib")

class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description = "Median income of the neighborhood")
    HouseAge: float = Field(gt=0, description = "Age of the house in years")
    AveRooms: float = Field(gt=0, description = "Average number of rooms per household")
    AveBedrms: float = Field(gt=0, description = "Average number of bedrooms per household")
    Population: float = Field(gt=0, description = "Population of the neighborhood")
    AveOccup: float = Field(gt=0, description = "Average number of occupants per household")
    Latitude: float = Field(ge=-90, le=90, description = "Latitude of the location")
    Longitude: float = Field(ge=-180, le=180, description = "Longitude of the location")

@app.get("/")
def home():
    return {
        "message": "California House Prediction api",
        "status": "success",
        "endpoint": "/predict"
    }

@app.get("/health")
def health():
    return {
        "message": "API is healthy",
        "status": "success"
    }

@app.post("/predict")
def predict(features: HouseFeatures):

    try:
        input_data = pd.DataFrame(
    [[
            features.MedInc,
            features.HouseAge,
            features.AveRooms,
            features.AveBedrms,
            features.Population,
            features.AveOccup,
            features.Latitude,
            features.Longitude
        ]], columns=columns
        )

        prediction = model.predict(input_data)
        return {
            "price": f"${prediction[0] * 100000:,.2f}",
            "price_short": f"${prediction[0] * 100000:,.2f}",
            "message": "Prediction successful",
            "status": "success"
        }

    except Exception as e:
     raise HTTPException(
            status_code = 500,
            detail = f"An error occurred during prediction: {str(e)}"
        )

@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code = 400,
            detail = "Invalid file format. Please upload a CSV file."
        )

    contents = await file.read()
    
    df = pd.read_csv(io.BytesIO(contents))
    required_columns = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise HTTPException(
            status_code = 400,
            detail = f"Missing required columns: {', '.join(missing_columns)}"
        )

    if df.empty:
        raise HTTPException(
            status_code = 400,
            detail = "The uploaded CSV file is empty."
        )

    try:
        predictions = model.predict(df[required_columns])

        df["predicted_columns_usd"] = predictions * 100000
        df["predicted_columns_usd"] = df["predicted_columns_usd"].apply(lambda x: f"${x:,.0f}")

        output = df.to_csv(index=False)

        return StreamingResponse(
            io.StringIO(output),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=predictions.csv"}
        )

    except Exception as e:
        raise HTTPException(
            status_code = 500,
            detail = f"An error occurred during prediction: {str(e)}"
        )