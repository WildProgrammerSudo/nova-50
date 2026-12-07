from fastapi.testclient import TestClient
from nova.api import app

def test_models_endpoint():
    response = TestClient(app).get("/v1/models")
    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "nova-50"
