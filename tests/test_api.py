from fastapi.testclient import TestClient

from app.api import app


client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict():
    payload = {
        "data": {
            "visit_date": "2021-06-15",
            "visit_time": "12:30:00",
            "visit_number": 2,
            "utm_source": "bByPQxmDaMXgpHeypKSM",
            "utm_medium": "referral",
            "utm_campaign": "LTuZkdKfxRGVceoWkVyg",
            "utm_adcontent": "JNHcPlZPxEMWDnRiyoBf",
            "utm_keyword": "IGUCNvHIlfHpROGcICit",
            "device_category": "mobile",
            "device_os": "Android",
            "device_brand": "Samsung",
            "device_screen_resolution": "412x915",
            "device_browser": "Chrome",
            "geo_country": "Russia",
            "geo_city": "Kazan",
        }
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "prediction" in data
    assert "probability" in data
    assert "threshold" in data

    assert data["prediction"] in [0, 1]
    assert 0 <= data["probability"] <= 1
