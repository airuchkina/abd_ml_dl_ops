import os
import pickle
from contextlib import asynccontextmanager
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np

MODEL_PATH =  "/models/model.pkl"


class PredictionInput(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as f:
        app.state.model = pickle.load(f)
    print(f"Модель загружена: {MODEL_PATH}")
    yield
    app.state.model = None


app = FastAPI(title="DZ_MLops", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: PredictionInput):
    X = pd.DataFrame([features.model_dump()])
    log_pred = app.state.model.predict(X)
    price = float((log_pred[0]))

    return {
        "predicted_price": round(price, 2),
        "input": features.model_dump(),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
