from pathlib import Path

import joblib
import pandas as pd
import pytest

SAMPLE_PATH = Path(__file__).parent / "data" / "sample.csv"
MODEL_PATH = Path(__file__).parent.parent / "models" / "model.pkl"

FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms",
    "beds", "minimum_nights", "neighbourhood_cleansed",
    "property_type", "room_type",
]
TARGET = "price"


@pytest.fixture
def raw_df():
    if not SAMPLE_PATH.exists():
        pytest.skip(f"sample.csv не найден: {SAMPLE_PATH}")
    return pd.read_csv(SAMPLE_PATH)


@pytest.fixture
def small_df(raw_df):
    df = raw_df[FEATURES + [TARGET]].copy()
    df = df.dropna().reset_index(drop=True)
    df["price"] = df["price"].astype(float)
    return df


@pytest.fixture(scope="session")
def trained_model():
    if not MODEL_PATH.exists():
        pytest.skip(f"Модель не найдена: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)
