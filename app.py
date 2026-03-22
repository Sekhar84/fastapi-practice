import pickle
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Iris Classifier API", version="1.0")

try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    print("Model loaded successfully")
except FileNotFoundError:
    model = None
    print("WARNING: model.pkl not found")

target_names = ["setosa", "versicolor", "virginica"]

class Features(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class Prediction(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None
    )

@app.get("/model-info")
def model_info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model": type(model).__name__,
        "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        "classes": target_names
    }

@app.post("/predict", response_model=Prediction)
def predict(features: Features):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    X = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    return Prediction(
        prediction=target_names[prediction],
        confidence=round(float(probabilities[prediction]), 3),
        probabilities={
            name: round(float(prob), 3)
            for name, prob in zip(target_names, probabilities)
        }
    )
