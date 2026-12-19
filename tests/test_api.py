from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def payload():
    return {
        "Quantity": 2,
        "Price": 5.5,
        "InvoiceLineCount": 3,
        "InvoiceTotalQuantity": 8,
        "InvoiceTotalValue": 44,
        "InvoiceDate": "2011-04-05T10:30:00"
    }

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["feature_count"] == 15

def test_prediction_endpoint():
    response = client.post("/predict", json=payload())
    assert response.status_code == 200
    body = response.json()
    assert "review_flag" in body
    assert "anomaly_score" in body
    assert "decision_score" in body
    assert "human verification" in body["notice"].lower()

def test_missing_required_field_returns_422():
    data = payload()
    data.pop("Price")
    response = client.post("/predict", json=data)
    assert response.status_code == 422
