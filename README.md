# California Housing Price Prediction API

A small machine-learning API that predicts a California district's median house value from the eight features in the scikit-learn California Housing dataset. This is an educational demo, not a property appraisal or financial tool.

## Features

- `POST /predict`: predict one district from JSON.
- `POST /predict_file`: add predictions to a CSV and return the resulting CSV.
- `GET /health`: lightweight health check.
- Interactive API documentation at `/docs`.

## Requirements and setup

Use Python 3.11 or newer. The model was saved with scikit-learn 1.9.1, so that version is pinned in `requirements.txt` for compatibility.

```bash
git lfs install
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Git LFS must be installed before cloning or downloading the model artifact. If the model file contains a short Git LFS pointer instead of the model, run `git lfs pull`.

## Run locally

```bash
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the endpoints.

## Single prediction example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "MedInc": 8.3252,
    "HouseAge": 41,
    "AveRooms": 6.984,
    "AveBedrms": 1.023,
    "Population": 322,
    "AveOccup": 2.555,
    "Latitude": 37.88,
    "Longitude": -122.23
  }'
```

The model target is measured in units of $100,000. The response includes the converted `price_usd` numeric value and a formatted `price` string.

## CSV batch prediction

The uploaded CSV must contain these columns: `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, and `Longitude`. The upload limit is 10 MiB.

```bash
curl -X POST http://127.0.0.1:8000/predict_file \
  -F "file=@houses.csv" \
  -o predictions.csv
```

The response preserves the input columns and adds `predicted_price_usd`.

## Train the model

```bash
python train.py
```

Training fetches the California Housing dataset through scikit-learn, evaluates a random forest using a held-out split, then writes `housing_model.joblib` and `model_columns.joblib` in the project directory. Training may require an internet connection the first time the dataset is downloaded.
