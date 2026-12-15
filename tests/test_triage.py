from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.domain import decide_priority
from app.main import app
from app.settings import ConfigurationError, Settings, parse_priority_threshold


def test_parse_priority_threshold_default_and_valid():
    assert parse_priority_threshold(None) == 0.70
    assert parse_priority_threshold("") == 0.70
    assert parse_priority_threshold("0.85") == 0.85
    assert parse_priority_threshold("0.0") == 0.0
    assert parse_priority_threshold("1.0") == 1.0


@pytest.mark.parametrize("bad_value", ["-0.1", "1.01", "nan", "abc", "inf"])
def test_parse_priority_threshold_rejects_invalid(bad_value: str):
    with pytest.raises(ConfigurationError):
        parse_priority_threshold(bad_value)


def test_decide_priority_threshold_rule():
    assert decide_priority(0.6999, 0.70) == "normal"
    assert decide_priority(0.70, 0.70) == "high"
    assert decide_priority(0.92, 0.70) == "high"


def test_health_ready_and_predict_200(monkeypatch: pytest.MonkeyPatch):
    model_file = Path("model/istidrak_logreg_v1.joblib")
    assert model_file.exists(), f"Missing model file at {model_file.resolve()}"

    monkeypatch.setenv("MODEL_PATH", str(model_file.resolve()))
    monkeypatch.setenv("PRIORITY_THRESHOLD", "0.70")

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        ready_resp = client.get("/ready")
        assert ready_resp.status_code == 200, ready_resp.text
        assert ready_resp.json()["status"] == "ready"

        pred_resp = client.post(
            "/v1/predict",
            json={
                "delay_hours": 60.0,
                "failed_delivery_attempts": 3,
                "alternative_available": False,
            },
        )
        assert pred_resp.status_code == 200, pred_resp.text
        body = pred_resp.json()
        assert body["priority"] in {"normal", "high"}
        assert 0.0 <= body["score"] <= 1.0
        assert body["threshold_used"] == 0.70
        assert isinstance(body["model_version"], str)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "delay_hours": -1.0,
            "failed_delivery_attempts": 1,
            "alternative_available": False,
        },
        {
            "delay_hours": 200.0,
            "failed_delivery_attempts": 1,
            "alternative_available": False,
        },
        {
            "delay_hours": 10.0,
            "failed_delivery_attempts": 1.5,
            "alternative_available": True,
        },
        {
            "delay_hours": 10.0,
            "failed_delivery_attempts": -1,
            "alternative_available": True,
        },
        {
            "delay_hours": 10.0,
            "failed_delivery_attempts": 11,
            "alternative_available": True,
        },
        {
            "delay_hours": 10.0,
            "failed_delivery_attempts": 1,
            "alternative_available": "yes",
        },
        {
            "delay_hours": 10.0,
            "failed_delivery_attempts": 1,
            "alternative_available": True,
            "extra_field": 123,
        },
    ],
)
def test_predict_validation_422(monkeypatch: pytest.MonkeyPatch, payload: dict):
    monkeypatch.setenv(
        "MODEL_PATH", str(Path("model/istidrak_logreg_v1.joblib").resolve())
    )
    with TestClient(app) as client:
        resp = client.post("/v1/predict", json=payload)
        assert resp.status_code == 422


def test_missing_model_returns_503_without_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODEL_PATH", "model/does_not_exist.joblib")

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503

        pred_resp = client.post(
            "/v1/predict",
            json={
                "delay_hours": 24.0,
                "failed_delivery_attempts": 2,
                "alternative_available": False,
            },
        )
        assert pred_resp.status_code == 503
        assert "priority" not in pred_resp.json()


def test_settings_from_env_invalid_threshold_raises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PRIORITY_THRESHOLD", "1.5")
    with pytest.raises(ConfigurationError):
        Settings.from_env()
