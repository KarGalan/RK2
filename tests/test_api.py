
import base64

from fastapi.testclient import TestClient
from PIL import Image

from app.api import app, model_service


client = TestClient(app)


def fake_generate(age_group, seed, n_images=1):
    return [
        Image.new("RGB", (64, 64), (120, 130, 140))
        for _ in range(n_images)
    ]


def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_has_device():
    response = client.get("/health")
    assert "device" in response.json()


def test_predict_valid(monkeypatch):
    monkeypatch.setattr(
        model_service,
        "generate",
        fake_generate,
    )

    response = client.post(
        "/predict",
        json={
            "age_group": "<35",
            "seed": 42,
            "n_images": 2,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["label"].startswith("SYNTHETIC")
    assert len(data["images_base64"]) == 2

    raw = base64.b64decode(data["images_base64"][0])
    assert raw.startswith(b"\x89PNG")


def test_predict_invalid_age_group():
    response = client.post(
        "/predict",
        json={
            "age_group": "unknown",
            "seed": 42,
            "n_images": 1,
        },
    )
    assert response.status_code == 422


def test_predict_invalid_image_count():
    response = client.post(
        "/predict",
        json={
            "age_group": "35+",
            "seed": 42,
            "n_images": 10,
        },
    )
    assert response.status_code == 422


def test_predict_negative_seed():
    response = client.post(
        "/predict",
        json={
            "age_group": "35+",
            "seed": -1,
            "n_images": 1,
        },
    )
    assert response.status_code == 422
