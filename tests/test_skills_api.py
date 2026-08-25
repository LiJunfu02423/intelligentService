from fastapi.testclient import TestClient

from api.main import create_app
from core.config import Settings


def test_skills_endpoint_exposes_loaded_skills():
    app = create_app(settings=Settings(api_auth_mode="disabled"))
    client = TestClient(app)

    response = client.get("/skills")

    assert response.status_code == 200
    body = response.json()
    assert "count" in body
    assert "skills" in body


def test_skills_reload_endpoint_reloads_skill_manager():
    app = create_app(settings=Settings(api_auth_mode="disabled"))
    client = TestClient(app)

    response = client.post("/skills/reload")

    assert response.status_code == 200
    assert "skills" in response.json()
