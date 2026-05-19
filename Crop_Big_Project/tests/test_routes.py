import pytest

from crop_recommender import create_app
from crop_recommender.config import PROJECT_ROOT, AppConfig


@pytest.fixture()
def client():
    app = create_app(AppConfig(data_path=PROJECT_ROOT / "crop_data.csv", testing=True))
    return app.test_client()


def test_home_page_loads(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"Crop Recommendation System" in response.data
    assert b"Wet Paddy Field" in response.data


def test_predict_page_returns_result(client):
    response = client.post(
        "/predict",
        data={
            "N": "90",
            "P": "42",
            "K": "43",
            "temperature": "20",
            "humidity": "82",
            "ph": "6.5",
            "rainfall": "200",
        },
    )

    assert response.status_code == 200
    assert b"Rice" in response.data
    assert b"Field Intelligence" in response.data
    assert b"Action Plan" in response.data
    assert b"Suitability score" in response.data
    assert b"Optimization Plan" in response.data


def test_predict_page_returns_validation_errors(client):
    response = client.post(
        "/predict",
        data={
            "N": "999",
            "P": "42",
            "K": "43",
            "temperature": "20",
            "humidity": "82",
            "ph": "6.5",
            "rainfall": "200",
        },
    )

    assert response.status_code == 400
    assert b"must be between" in response.data


def test_api_predict_returns_json(client):
    response = client.post(
        "/api/predict",
        json={
            "N": 90,
            "P": 42,
            "K": 43,
            "temperature": 20,
            "humidity": 82,
            "ph": 6.5,
            "rainfall": 200,
        },
    )

    assert response.status_code == 200
    assert response.json["crop"] == "Rice"
    assert response.json["suitability"] == 100.0
    assert response.json["guidance"]["water"]
    assert len(response.json["insights"]) == 7
    assert len(response.json["drivers"]) == 4
    assert response.json["correction_plan"] == []
    assert response.json["model"]["sample_count"] == 15


def test_health_returns_model_status(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json["status"] == "ok"
    assert response.json["model_loaded"] is True


def test_security_headers_are_set(client):
    response = client.get("/")

    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"


def test_api_not_found_returns_json(client):
    response = client.get("/api/missing")

    assert response.status_code == 404
    assert response.json == {"error": "Not found"}
