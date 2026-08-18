from fastapi.testclient import TestClient

from carerouter.api import app

client = TestClient(app)


def test_route_appointment():
    r = client.post("/route", json={"message": "I need to reschedule my appointment next week"})
    assert r.status_code == 200
    assert r.json()["category"] == "appointment"


def test_route_urgent():
    r = client.post("/route", json={"message": "crushing chest pain and dizziness right now"})
    assert r.json()["category"] == "urgent"


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["demos"] > 0
