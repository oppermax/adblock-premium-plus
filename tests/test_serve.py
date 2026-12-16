import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serve.app import app
from src.intel_products import load_model


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_lists_both_models(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert set(r.json()["models"]) == {"tracker", "pdf"}


def test_pdf_prediction_applies_stored_threshold(client):
    _, meta = load_model("domain2_pdf_malware")
    r = client.post("/predict/pdf", json={"instances": [{}, {"PdfSize": 12.0}]})
    assert r.status_code == 200
    body = r.json()
    assert body["threshold"] == meta["threshold"]
    for p in body["predictions"]:
        assert 0 <= p["score"] <= 1
        assert p["is_threat"] == (p["score"] >= meta["threshold"])


def test_matches_offline_scoring(client):
    from src.intel_products import score

    model, meta = load_model("domain1_tracker_radar")
    X = pd.DataFrame([{c: 0.0 for c in meta["input_columns"]}])
    expected = score(model, meta, X)[0]
    r = client.post("/predict/tracker", json={"instances": [X.iloc[0].to_dict()]})
    assert r.json()["predictions"][0]["score"] == pytest.approx(expected)


def test_rejects_unknown_features_and_unknown_model(client):
    assert client.post("/predict/pdf", json={"instances": [{"nope": 1}]}).status_code == 422
    assert client.post("/predict/other", json={"instances": [{}]}).status_code == 404
