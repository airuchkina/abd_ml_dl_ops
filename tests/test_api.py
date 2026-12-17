from fastapi.testclient import TestClient

import numpy as np
from api.api import app
from tests.conftest import FEATURES, TARGET


def test_predict_ok(trained_model):
    app.state.model = trained_model
    client = TestClient(app)

    payload = {
        "latitude": 51.51,
        "longitude": -0.13,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Camden",
        "property_type": "Apartment",
        "room_type": "Entire home/apt",
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["predicted_price"], (int, float))
    assert body["predicted_price"] > 0

    assert np.isclose(body["predicted_price"], 188.68, atol=0.01), (
        f"Предсказание не совпало: ожидалось {188.68}, получено {body['predicted_price']}"
    )


def test_predict_validation_error():
    client = TestClient(app)
    response = client.post("/predict", json={"latitude": 51.51})
    assert response.status_code == 422


def test_health():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

